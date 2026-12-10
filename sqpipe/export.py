"""Write segmentation / part samples / superquadrics to disk."""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict, List, Optional

import numpy as np
import trimesh

from .part_samples import CanonicalFrame, PartSample
from .pipeline import PipelineResult
from .segmentation import Segmentation

# tab20 without its grays (gray marks unassigned faces)
_PALETTE = np.array([
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
    [140, 86, 75], [227, 119, 194], [188, 189, 34], [23, 190, 207], [174, 199, 232],
    [255, 187, 120], [152, 223, 138], [255, 152, 150], [197, 176, 213], [196, 156, 148],
    [247, 182, 210], [219, 219, 141], [158, 218, 229]], dtype=np.uint8)
GRAY = np.array([160, 160, 160, 255], np.uint8)

SQ_CONVENTIONS = {
    "frame": "original input mesh coordinates",
    "implicit": "F = (|x/a1|^(2/e2) + |y/a2|^(2/e2))^(e2/e1) + |z/a3|^(2/e1), "
                "[x,y,z] = R^T (p - t); F < 1 inside",
    "eps": "[e1, e2]", "scale": "[a1, a2, a3] semi-axes",
    "rotation_matrix": "columns are the local axes in the input frame",
    "euler_zyx": "intrinsic Z-Y-X (R = Rz Ry Rx), radians",
}


def color(k: int) -> np.ndarray:
    return np.r_[_PALETTE[k % len(_PALETTE)], 255].astype(np.uint8)


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _clean_nan(o):
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _clean_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_nan(v) for v in o]
    return o


def _dump(obj, path):
    with open(path, "w") as fh:
        json.dump(_clean_nan(json.loads(json.dumps(obj, default=_json_default))), fh, indent=2)


def _seg_mesh(seg: Segmentation, face_sets: List[np.ndarray]) -> trimesh.Trimesh:
    rgba = np.tile(GRAY, (len(seg.mesh.faces), 1))
    for k, I in enumerate(face_sets):
        rgba[I] = color(k)
    m = trimesh.Trimesh(seg.to_original(seg.mesh.vertices), seg.mesh.faces, process=False)
    m.visual.face_colors = rgba
    return m


# ------------------------------------------------------------- part samples
def save_part_samples(samples: List[PartSample], path: str, seg: Optional[Segmentation] = None):
    """All samples in one .npz, ready to batch into a network:

    points/normals (P, N, 3) float32 and is_cap (P, N) in each part's canonical
    frame; frame_center (P, 3), frame_scale (P,), frame_rotation (P, 3, 3) with
    p_mesh = scale * R @ p + center; part_id, parent (-1 = none), depth, diag,
    area, concavity (P,); face_indices concatenated with face_offsets (P + 1).
    With ``seg``: norm_center / norm_scale, where p_original = p_mesh / norm_scale + norm_center.
    """
    if not samples:
        raise ValueError("no samples to save")
    faces = [s.face_indices for s in samples]
    data = {
        "points": np.stack([s.points for s in samples]).astype(np.float32),
        "normals": np.stack([s.normals for s in samples]).astype(np.float32),
        "is_cap": np.stack([s.is_cap for s in samples]),
        "frame_center": np.stack([s.frame.center for s in samples]),
        "frame_scale": np.array([s.frame.scale for s in samples]),
        "frame_rotation": np.stack([s.frame.rotation for s in samples]),
        "part_id": np.array([s.part_id for s in samples]),
        "parent": np.array([-1 if s.parent is None else s.parent for s in samples]),
        "depth": np.array([s.depth for s in samples]),
        "diag": np.array([s.diag for s in samples]),
        "area": np.array([s.area for s in samples]),
        "concavity": np.array([s.concavity for s in samples]),
        "face_indices": np.concatenate(faces),
        "face_offsets": np.r_[0, np.cumsum([len(f) for f in faces])],
    }
    if seg is not None:
        data["norm_center"] = seg.norm_center
        data["norm_scale"] = np.float64(seg.norm_scale)
    np.savez_compressed(path, **data)


def load_part_samples(path: str) -> List[PartSample]:
    d = np.load(path)
    off = d["face_offsets"]
    out = []
    for i in range(len(d["part_id"])):
        fr = CanonicalFrame(d["frame_center"][i], float(d["frame_scale"][i]), d["frame_rotation"][i])
        out.append(PartSample(
            part_id=int(d["part_id"][i]), face_indices=d["face_indices"][off[i]:off[i + 1]],
            points=d["points"][i].astype(np.float64), normals=d["normals"][i].astype(np.float64),
            is_cap=d["is_cap"][i], frame=fr, diag=float(d["diag"][i]), area=float(d["area"][i]),
            concavity=float(d["concavity"][i]), depth=int(d["depth"][i]),
            parent=None if d["parent"][i] < 0 else int(d["parent"][i])))
    return out


def _samples_ply(samples: List[PartSample], seg: Segmentation, colors=None) -> trimesh.PointCloud:
    pts, cols = [], []
    for k, s in enumerate(samples):
        c = np.tile(color(k) if colors is None else colors[k], (s.n_points, 1))
        c[s.is_cap, :3] = c[s.is_cap, :3] // 2 + 127          # caps drawn lighter
        pts.append(seg.to_original(s.points_mesh_frame()))
        cols.append(c)
    return trimesh.PointCloud(np.concatenate(pts), colors=np.concatenate(cols))


def save_segmentation(seg: Segmentation, samples: List[PartSample], out_dir: str,
                      stem: str = "result", params=None, skipped=None) -> Dict[str, str]:
    """Stage 1-2 outputs: coloured segmentation, part samples (.npz + .ply), JSON."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {"seg_ply": os.path.join(out_dir, f"{stem}_segmentation.ply"),
             "json": os.path.join(out_dir, f"{stem}_segmentation.json")}
    _seg_mesh(seg, [s.face_indices for s in samples]).export(paths["seg_ply"])
    if samples:
        paths["samples_npz"] = os.path.join(out_dir, f"{stem}_part_samples.npz")
        save_part_samples(samples, paths["samples_npz"], seg)
        paths["samples_ply"] = os.path.join(out_dir, f"{stem}_part_samples.ply")
        _samples_ply(samples, seg).export(paths["samples_ply"])
    _dump({
        "format": "sqpipe-segmentation/1",
        "normalization": {"center": seg.norm_center, "scale": seg.norm_scale,
                          "note": "mesh frame = (original - center) * scale"},
        "segmentation_params": vars(seg.params),
        "pipeline_params": asdict(params) if params is not None else None,
        "n_lcd_parts": len(seg.parts),
        "parts": [{"index": k, "id": s.part_id, "n_faces": int(len(s.face_indices)),
                   "n_cap_points": int(s.is_cap.sum()), "area": s.area, "diag": s.diag,
                   "lcd_concavity": s.concavity, "color_rgba": color(k)}
                  for k, s in enumerate(samples)],
        "skipped_parts": skipped or [],
    }, paths["json"])
    return paths


# ------------------------------------------------------------- full result
def save_result(result: PipelineResult, out_dir: str, stem: str = "result",
                extra_meta: Optional[Dict] = None) -> Dict[str, str]:
    """Stage 1-4 outputs: superquadric JSON / PLY / GLB, segmentation of the
    final primitives, and the samples each primitive was fitted to."""
    os.makedirs(out_dir, exist_ok=True)
    seg = result.segmentation
    paths = save_segmentation(seg, result.samples, out_dir, stem, result.params, result.skipped)
    paths["json_sq"] = os.path.join(out_dir, f"{stem}_superquadrics.json")
    _dump({
        "format": "sqpipe-superquadrics/1",
        "conventions": SQ_CONVENTIONS,
        "normalization": {"center": seg.norm_center, "scale": seg.norm_scale},
        "segmentation_params": vars(seg.params),
        "pipeline_params": asdict(result.params),
        "metrics": result.metrics, "timings": result.timings,
        "skipped_parts": result.skipped,
        "superquadrics": [{"index": k, **f.summary(), **f.sq.to_dict(), "color_rgba": color(k)}
                          for k, f in enumerate(result.fits)],
        **(extra_meta or {}),
    }, paths["json_sq"])
    if result.fits:
        meshes = []
        for k, f in enumerate(result.fits):
            m = f.sq.to_mesh()
            m.visual.face_colors = np.tile(color(k), (len(m.faces), 1))
            meshes.append(m)
        paths["sq_ply"] = os.path.join(out_dir, f"{stem}_superquadrics.ply")
        trimesh.util.concatenate(meshes).export(paths["sq_ply"])
        paths["sq_glb"] = os.path.join(out_dir, f"{stem}_superquadrics.glb")
        trimesh.Scene(meshes).export(paths["sq_glb"])
        # final face sets (after splits), coloured like the primitives
        paths["final_seg_ply"] = os.path.join(out_dir, f"{stem}_final_segmentation.ply")
        _seg_mesh(seg, [f.sample.face_indices for f in result.fits]).export(paths["final_seg_ply"])
        paths["fitted_points_ply"] = os.path.join(out_dir, f"{stem}_fitted_points.ply")
        _samples_ply([f.sample for f in result.fits], seg).export(paths["fitted_points_ply"])
    return paths
