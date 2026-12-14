"""Mesh segmentation with "Learning Convex Decomposition via Feature Fields" (LCD).

Wraps the official NVIDIA implementation
(https://github.com/nv-tlabs/learning-convex-decomposition, Apache-2.0;
Yang, Huang, Uy, Sharp, CVPR 2026). The repository is imported from a local
clone, not vendored: point ``repo_root`` (or the ``LCD_ROOT`` environment
variable) at it and pass the pretrained checkpoint ``model_convexdecomp.ckpt``.

The wrapper follows the repository's own inference path step by step
(``test.py`` -> ``InferenceData.__getitem__`` -> ``Model.predict_step`` ->
``convex_decomposition``) but returns the parts in memory instead of writing
hull files. It also keeps the patch graph and patch features, so
:meth:`Segmentation.split` can bisect a part again with the same feature-space
ward split the decomposition uses. Parts are never merged.
"""
from __future__ import annotations

import contextlib
import multiprocessing
import os
import random
import sys
import tempfile
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import trimesh

# ----------------------------------------------------------------- repo import
_LCD_ROOT: Optional[str] = None


def resolve_lcd_root(repo_root: Optional[str] = None) -> str:
    root = repo_root or os.environ.get("LCD_ROOT")
    if not root:
        raise RuntimeError(
            "Path to nv-tlabs/learning-convex-decomposition not given. Pass "
            "--lcd-root or set the LCD_ROOT environment variable.")
    root = os.path.abspath(os.path.expanduser(root))
    if not os.path.isfile(os.path.join(root, "model", "decompose.py")):
        raise RuntimeError(f"{root} does not look like a learning-convex-decomposition clone")
    return root


def import_lcd(repo_root: Optional[str] = None):
    """Put the LCD repo on ``sys.path`` and return (decompose, dataloader, utils)."""
    global _LCD_ROOT
    root = resolve_lcd_root(repo_root)
    if _LCD_ROOT is None:
        if root not in sys.path:
            sys.path.insert(0, root)
        _LCD_ROOT = root
    elif _LCD_ROOT != root:
        raise RuntimeError(f"LCD repo already imported from {_LCD_ROOT}, not {root}")

    with warnings.catch_warnings():          # pymeshlab plugin noise on headless hosts
        warnings.simplefilter("ignore")
        from model import decompose as lcd_decompose      # noqa: E402
        from model import dataloader as lcd_dataloader    # noqa: E402
        from model import utils as lcd_utils              # noqa: E402
    _guard_split(lcd_decompose)
    _guard_concavity(lcd_decompose)
    return lcd_decompose, lcd_dataloader, lcd_utils


def _guard_concavity(lcd_decompose):
    """Upstream ``concavity`` builds a convex hull of the node and raises a
    QhullError when a split leaves a half with < 4 vertices or all of them
    coplanar. Such a piece is flat, hence convex: report concavity 0 so LCD
    makes it a leaf (the pipeline later skips it as too small)."""
    fn = lcd_decompose.concavity
    if getattr(fn, "_sqpipe_guarded", False):
        return

    def guarded(submesh, *args, **kwargs):
        v = np.asarray(submesh.vertices)
        if len(v) < 4 or np.linalg.matrix_rank(v - v.mean(0), tol=1e-9) < 3:
            return 0.0
        try:
            return fn(submesh, *args, **kwargs)
        except Exception as exc:  # qhull precision failures on near-degenerate pieces
            if type(exc).__name__ == "QhullError":
                return 0.0
            raise

    guarded._sqpipe_guarded = True
    lcd_decompose.concavity = guarded


def _guard_split(lcd_decompose):
    """Upstream ``split_k2_features`` raises when a node whose concavity is still
    above eps covers fewer than two surface patches (ward clustering needs >= 2
    samples). Return an empty half instead; ``convex_decomposition`` already
    turns that into a leaf."""
    fn = lcd_decompose.split_k2_features
    if getattr(fn, "_sqpipe_guarded", False):
        return

    def guarded(face_indices, face_to_patch, PP_global_components, Xp_global):
        I = np.asarray(face_indices, dtype=np.int64)
        pid = face_to_patch[I]
        if np.unique(pid[pid >= 0]).size < 2:
            return I, np.zeros(0, dtype=np.int64)
        return fn(face_indices, face_to_patch, PP_global_components, Xp_global)

    guarded._sqpipe_guarded = True
    lcd_decompose.split_k2_features = guarded


# ------------------------------------------------------------------ data types
@dataclass
class Part:
    id: int
    face_indices: np.ndarray            # indices into Segmentation.mesh.faces
    concavity: float                    # LCD concavity (normalized units); NaN for split children
    depth: int = 0                      # 0 = produced by LCD itself, >0 = split refinement
    parent: Optional[int] = None        # id of the part it was split from


@dataclass
class SegmentationParams:
    eps: float = 0.10                   # LCD concavity threshold (normalized units)
    max_parts: int = 100                # hard cap on part count (LCD default)
    interior_samples: int = 10000       # LCD decomp.interior_samples
    concavity_samples: int = 6000       # LCD decomp.concavity_samples
    pc_num_pts: int = 100000            # surface points fed to the network (configs/example.yaml)
    patch_k: int = 20000                # LCD dataset.patch_K
    refine_ratio: int = 80000           # LCD dataset.refine_ratio
    seed: int = 42


@dataclass
class Segmentation:
    mesh: trimesh.Trimesh               # preprocessed mesh in LCD's normalized frame
    norm_center: np.ndarray             # original = normalized / norm_scale + norm_center
    norm_scale: float
    parts: List[Part]
    face_features: np.ndarray           # (F, C) per-face features used for clustering
    face_to_patch: np.ndarray
    pp_components: Dict[str, np.ndarray]
    patch_features: np.ndarray
    params: SegmentationParams
    _lcd_decompose: object = field(default=None, repr=False)

    def to_original(self, pts: np.ndarray) -> np.ndarray:
        return np.asarray(pts) / self.norm_scale + self.norm_center

    def face_labels(self) -> np.ndarray:
        """Part index per face (-1 = unassigned)."""
        labels = -np.ones(len(self.mesh.faces), dtype=np.int64)
        for k, p in enumerate(self.parts):
            labels[p.face_indices] = k
        return labels

    def split(self, face_indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Bisect a face set with LCD's feature-space ward split on the patch graph."""
        face_indices = np.asarray(face_indices, dtype=np.int64)
        try:
            return self._lcd_decompose.split_k2_features(
                face_indices, self.face_to_patch, self.pp_components, self.patch_features)
        except Exception as exc:  # degenerate patch graphs
            warnings.warn(f"split failed ({exc}); keeping the part whole")
            return face_indices, np.zeros(0, dtype=np.int64)


# --------------------------------------------------------------- preprocessing
def load_mesh(path: str) -> trimesh.Trimesh:
    """Load any trimesh-readable mesh; scenes are flattened into one mesh."""
    mesh = trimesh.load(path, force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{path} did not load as a triangle mesh")
    return mesh


def watertight_remesh(mesh: trimesh.Trimesh, repo_root: Optional[str] = None) -> trimesh.Trimesh:
    """LCD's optional watertight remesh (mesh2sdf + marching cubes + tetgen),
    returned in the input's frame. Needs mesh2sdf, tetgen and vtk."""
    root = resolve_lcd_root(repo_root)
    pre = os.path.join(root, "preprocess")
    if pre not in sys.path:
        sys.path.insert(0, pre)
    import preprocess_input  # noqa: E402  (LCD module)

    bmin, bmax = mesh.bounds
    center = 0.5 * (bmin + bmax)
    s = 2.0 / float(np.max(bmax - bmin))
    unit = trimesh.Trimesh((mesh.vertices - center) * s, mesh.faces, process=False)
    wt = preprocess_input.water_tight_remesh(unit)
    wt.vertices = wt.vertices / s + center
    return wt


def prepare_mesh(mesh: trimesh.Trimesh, params: SegmentationParams,
                 repo_root: Optional[str] = None):
    """Same steps as ``InferenceData.__getitem__``: normalize -> clean ->
    triangulate -> refine large faces -> sample point cloud -> patch graph."""
    _, lcd_dl, lcd_utils = import_lcd(repo_root)
    mesh = mesh.copy()
    # these two InferenceData methods never touch ``self``
    mesh, center, scale = lcd_dl.InferenceData.normalize_mesh(None, mesh)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mesh = lcd_dl.InferenceData.preprocess_mesh(None, mesh)
    mesh.faces = lcd_utils.quad_to_triangle_mesh(mesh.faces)
    mesh = lcd_utils.refine_large_faces(mesh, params.refine_ratio)
    mesh = trimesh.Trimesh(np.asarray(mesh.vertices, dtype=np.float64),
                           np.asarray(mesh.faces, dtype=np.int64), process=False)

    if not mesh.is_watertight:
        warnings.warn(
            "Input mesh is not watertight. LCD's concavity test samples interior "
            "points by ray parity and can mis-split open meshes; consider --watertight.")

    pc, _ = trimesh.sample.sample_surface(mesh, params.pc_num_pts, seed=params.seed)
    _, face_to_patch, pp = lcd_utils.build_global_patches_numba(
        mesh.vertices, mesh.faces, K=params.patch_k, seed=params.seed)
    pp = pp.tocoo()
    pp_components = {"row": pp.row.astype(np.int64), "col": pp.col.astype(np.int64),
                     "data": pp.data, "shape": np.int64(pp.shape[0])}
    return (mesh, np.asarray(center, np.float64), float(scale), np.asarray(pc, np.float32),
            np.asarray(face_to_patch), pp_components)


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    # LCD calls trimesh.sample.sample_surface without a seed; newer trimesh then draws
    # from a module-level generator seeded from OS entropy, which np.random.seed does
    # not touch. Without this, concavities (and so occasionally the parts) vary per run.
    if hasattr(trimesh.util, "_RANDOM_DEFAULT"):
        trimesh.util._RANDOM_DEFAULT = np.random.default_rng(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ------------------------------------------------------------------ segmenters
class _BaseSegmenter:
    normalize_features = True           # LCD L2-normalizes per-face features

    def __init__(self, repo_root: Optional[str] = None,
                 params: Optional[SegmentationParams] = None):
        self.repo_root = resolve_lcd_root(repo_root)
        self.params = params or SegmentationParams()
        self.lcd_decompose, _, _ = import_lcd(self.repo_root)

    def face_features(self, mesh: trimesh.Trimesh, pc: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def segment(self, mesh: trimesh.Trimesh) -> Segmentation:
        prep = self._prepare(mesh)
        return self._assemble(prep, _decompose_parts(self.repo_root, self.params, *_decomp_args(prep)))

    def segment_many(self, items: Iterable[Tuple[Any, Any]], workers: Optional[int] = None
                     ) -> Iterator[Tuple[Any, Any]]:
        """Segment many meshes, overlapping the GPU feature pass with LCD's CPU-bound
        decomposition (which runs in ``workers`` spawned processes; default: one per
        CPU). ``items`` yields ``(key, mesh_or_path)``; this yields ``(key, Segmentation)``
        or ``(key, exception)`` in completion order. Results are identical to
        :meth:`segment` (the decomposition is re-seeded per mesh)."""
        workers = int(workers or os.cpu_count() or 1)
        if workers <= 1:
            for key, m in items:
                try:
                    yield key, self.segment(_as_mesh(m))
                except Exception as e:          # noqa: BLE001  (reported to the caller)
                    yield key, e
            return

        ctx = multiprocessing.get_context("spawn")    # CUDA is live here: never fork
        it = iter(items)
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=import_lcd,
                                 initargs=(self.repo_root,)) as ex:
            pending: Dict[Any, Tuple[Any, Dict]] = {}
            exhausted = False
            while pending or not exhausted:
                # keep one mesh prepared beyond the busy workers so none of them idles
                while not exhausted and len(pending) <= workers:
                    try:
                        key, m = next(it)
                    except StopIteration:
                        exhausted = True
                        break
                    try:
                        prep = self._prepare(_as_mesh(m))
                    except Exception as e:      # noqa: BLE001
                        yield key, e
                        continue
                    fut = ex.submit(_decompose_parts, self.repo_root, self.params, *_decomp_args(prep))
                    pending[fut] = (key, prep)
                if not pending:
                    break
                done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
                for fut in done:
                    key, prep = pending.pop(fut)
                    try:
                        yield key, self._assemble(prep, fut.result())
                    except Exception as e:      # noqa: BLE001
                        yield key, e

    # stage A (main process, uses the GPU): preprocessing + per-face features
    def _prepare(self, mesh: trimesh.Trimesh) -> Dict:
        p = self.params
        _seed_everything(p.seed)
        mesh_n, center, scale, pc, face_to_patch, pp_components = prepare_mesh(
            mesh, p, self.repo_root)
        feats = np.asarray(self.face_features(mesh_n, pc), dtype=np.float32)
        if self.normalize_features:
            feats = feats / np.clip(np.linalg.norm(feats, axis=-1, keepdims=True), 1e-12, None)
        return {"mesh": mesh_n, "center": center, "scale": scale, "feats": feats,
                "face_to_patch": face_to_patch, "pp_components": pp_components}

    # stage C (main process): wrap stage B's parts into a Segmentation
    def _assemble(self, prep: Dict, raw_parts: List[Tuple[np.ndarray, float]]) -> Segmentation:
        parts = [Part(id=k, face_indices=faces, concavity=c)
                 for k, (faces, c) in enumerate(raw_parts) if len(faces) > 0]
        patch_feats = self.lcd_decompose.build_patch_mean_features(prep["face_to_patch"], prep["feats"])
        return Segmentation(mesh=prep["mesh"], norm_center=prep["center"], norm_scale=prep["scale"],
                            parts=parts, face_features=prep["feats"],
                            face_to_patch=prep["face_to_patch"],
                            pp_components=prep["pp_components"], patch_features=patch_feats,
                            params=self.params, _lcd_decompose=self.lcd_decompose)


def _as_mesh(m) -> trimesh.Trimesh:
    return m if isinstance(m, trimesh.Trimesh) else load_mesh(m)


def _decomp_args(prep: Dict) -> Tuple:
    m = prep["mesh"]
    return (np.asarray(m.vertices), np.asarray(m.faces), prep["feats"],
            prep["face_to_patch"], prep["pp_components"])


def _decompose_parts(repo_root: str, p: SegmentationParams, vertices: np.ndarray,
                     faces: np.ndarray, feats: np.ndarray, face_to_patch: np.ndarray,
                     pp_components: Dict) -> List[Tuple[np.ndarray, float]]:
    """Stage B (CPU only, picklable so it can run in a worker process): LCD's
    recursive concavity-driven bisection. Returns ``[(face_indices, concavity)]``."""
    lcd_decompose, _, _ = import_lcd(repo_root)
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    _seed_everything(p.seed)        # LCD's sampling also draws from the global RNG
    # trimesh warns about volume/centroid of the open sub-meshes LCD builds; harmless
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings(), \
            np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        raw = lcd_decompose.convex_decomposition(
            mesh=mesh, face_feats=feats, eps=p.eps, max_parts=p.max_parts,
            save_dir=tmp, seed=p.seed, interior_samples=p.interior_samples,
            n_samples=p.concavity_samples, face_to_patch=face_to_patch,
            PP_global_components=pp_components)
    return [(np.asarray(r["faces"], dtype=np.int64), float(r["concavity"])) for r in raw]


class ConvexDecompSegmenter(_BaseSegmenter):
    """Pretrained LCD feature field + LCD decomposition. Needs a CUDA GPU (the
    model's PVCNN point encoder has CUDA-only kernels)."""

    def __init__(self, ckpt_path: str, repo_root: Optional[str] = None,
                 params: Optional[SegmentationParams] = None,
                 config_file: Optional[str] = None,
                 config_overrides: Sequence[str] = (),
                 device: str = "cuda", amp: bool = True):
        super().__init__(repo_root, params)
        import torch

        if not device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("The LCD feature network needs a CUDA GPU "
                               "(its PVCNN encoder is CUDA-only). Use "
                               "--debug-segmenter to exercise the pipeline on CPU.")
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(ckpt_path)

        from model.config.defaults import _C          # LCD config defaults
        cfg = _C.clone()
        cfg.merge_from_file(config_file or os.path.join(self.repo_root, "configs", "example.yaml"))
        cfg.merge_from_list(list(config_overrides))
        cfg.dataset.pc_num_pts = self.params.pc_num_pts
        self.cfg = cfg

        from model.model_trainer import Model         # LCD Lightning module
        model = Model(cfg)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"checkpoint is missing {len(missing)} weights "
                               f"(e.g. {missing[:3]}); wrong config or checkpoint?")
        if unexpected:
            warnings.warn(f"checkpoint has {len(unexpected)} unused keys (e.g. {unexpected[:3]})")
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.amp = amp                     # test.py runs Lightning with precision="16-mixed"

    def face_features(self, mesh: trimesh.Trimesh, pc: np.ndarray) -> np.ndarray:
        """Same computation as ``Model.predict_step`` up to the clustering call."""
        import torch
        m = self.model
        amp_ctx = (torch.autocast("cuda", dtype=torch.float16) if self.amp
                   else contextlib.nullcontext())
        with torch.no_grad(), amp_ctx:
            pc_t = torch.from_numpy(pc).to(self.device, torch.float32).reshape(1, -1, 3)
            pc_feat = m.pvcnn(pc_t, pc_t)
            planes = m.triplane_transformer(pc_feat)
            _, part_planes = torch.split(planes, [64, planes.shape[2] - 64], dim=2)
            V = torch.from_numpy(np.asarray(mesh.vertices, np.float32)).to(self.device)
            F = torch.from_numpy(np.asarray(mesh.faces, np.int64)).to(self.device)
            pts = m.sample_points(V, F, 1).reshape(1, -1, 3).to(torch.float32)
            feat, _ = m.sample_and_mean_memory_save_version(part_planes, pts, 1)
        return feat[0].float().cpu().numpy()


class GeometricDebugSegmenter(_BaseSegmenter):
    """CPU-only stand-in for development and tests. NOT the learned LCD features.

    Per-face feature = midpoint between the face centre and the first surface
    hit of a ray cast inward along the negative normal (a crude medial-axis
    proxy, so opposite faces of one convex piece get similar features). The
    features then go through the same LCD concavity-driven decomposition, so
    everything downstream of segmentation can run without a GPU.
    """

    normalize_features = False

    def face_features(self, mesh: trimesh.Trimesh, pc: np.ndarray) -> np.ndarray:
        from trimesh.ray.ray_pyembree import RayMeshIntersector
        c = mesh.triangles_center
        n = mesh.face_normals
        hits, ray_idx, _ = RayMeshIntersector(mesh).intersects_location(
            c - 1e-4 * n, -n, multiple_hits=False)
        mid = c.copy()
        mid[ray_idx] = 0.5 * (c[ray_idx] + hits)
        return mid
