"""Mesh -> LCD segmentation -> per-part samples -> your fitter -> superquadrics.

Stages:

1. ``segmenter.segment(mesh)``      LCD convex decomposition (parts = face sets)
2. ``prepare_parts(seg, ...)``      fixed-size point clouds in canonical frames
3. ``fit_parts(seg, samples, ...)`` your ``PrimitiveFitter.fit_batch``; results
                                     mapped back to the input frame + fit error
4. optional split-only refinement: a part whose primitive fits poorly is
   bisected with LCD's feature-space split, both halves are refit, and the
   split is kept only if the area-weighted error drops enough. Runs level by
   level so every level is one ``fit_batch`` call. Parts are never merged.
"""
from __future__ import annotations

import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .fitter import PrimitiveFitter
from .part_samples import PartSample, sample_part
from .segmentation import Segmentation
from .superquadric import Superquadric


@dataclass
class PipelineParams:
    # part sampling (None = take the value from the fitter's class attributes)
    n_points: Optional[int] = None
    frame: Optional[str] = None
    point_mode: Optional[str] = None
    cap_tol_rel: float = 0.03           # hull point is a cap point if farther than this * part diag
    max_cap_ratio: float = 0.5          # at most this fraction of a sample can be cap points
    min_part_faces: int = 8             # smaller parts are skipped ...
    min_part_area_frac: float = 1e-4    # ... as are parts below this fraction of total area
    # split-only refinement (no merging)
    split_refine: bool = False
    split_max_depth: int = 2            # extra bisection levels below an LCD part
    split_chamfer_rel: float = 0.04     # split if chamfer / part diagonal exceeds this
    split_min_gain: float = 0.15        # keep a split only if error drops by >= 15 %
    error_samples: int = 2000           # superquadric surface samples for the fit error
    seed: int = 0

    def resolved(self, fitter: Optional[PrimitiveFitter]) -> "PipelineParams":
        p = PipelineParams(**asdict(self))
        p.n_points = p.n_points or (fitter.n_points if fitter else 2048)
        p.frame = p.frame or (fitter.frame if fitter else "pca")
        p.point_mode = p.point_mode or (fitter.point_mode if fitter else "surface+cap")
        return p


@dataclass
class PartFit:
    sample: PartSample
    sq: Superquadric                    # input mesh's original frame
    sq_mesh: Superquadric               # LCD normalized frame (same as sample.points_mesh_frame())
    chamfer: float                      # mean two-way distance to the part sample, original units
    chamfer_rel: float                  # chamfer / part bbox diagonal
    fit_seconds: float                  # share of the fit_batch call

    def summary(self) -> Dict:
        s = self.sample
        return {"id": s.part_id, "parent": s.parent, "depth": s.depth,
                "n_faces": int(len(s.face_indices)), "n_points": s.n_points,
                "n_cap_points": int(s.is_cap.sum()), "chamfer": self.chamfer,
                "chamfer_rel": self.chamfer_rel,
                "lcd_concavity": None if np.isnan(s.concavity) else s.concavity,
                "fit_seconds": self.fit_seconds}


@dataclass
class PipelineResult:
    segmentation: Segmentation
    samples: List[PartSample]           # stage-2 output for the LCD parts
    fits: List[PartFit]                 # final primitives (after any splits)
    skipped: List[Dict]
    params: PipelineParams
    metrics: Dict = field(default_factory=dict)
    timings: Dict = field(default_factory=dict)

    @property
    def superquadrics(self) -> List[Superquadric]:
        return [f.sq for f in self.fits]


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    da, _ = cKDTree(b).query(a, workers=-1)
    db, _ = cKDTree(a).query(b, workers=-1)
    return 0.5 * (float(da.mean()) + float(db.mean()))


# ------------------------------------------------------------------ stage 2
def _sample(seg: Segmentation, faces: np.ndarray, p: PipelineParams, part_id: int,
            concavity: float = float("nan"), depth: int = 0,
            parent: Optional[int] = None) -> Optional[PartSample]:
    return sample_part(seg.mesh, faces, p.n_points, p.point_mode, p.frame, p.cap_tol_rel,
                       p.max_cap_ratio, seed=p.seed + 7919 * part_id, part_id=part_id,
                       concavity=concavity, depth=depth, parent=parent)


def prepare_parts(seg: Segmentation, params: Optional[PipelineParams] = None,
                  fitter: Optional[PrimitiveFitter] = None
                  ) -> Tuple[List[PartSample], List[Dict]]:
    """Fixed-size, canonicalized point clouds for every LCD part (the fitter input)."""
    p = (params or PipelineParams()).resolved(fitter)
    total_area = float(seg.mesh.area)
    samples, skipped = [], []
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        for part in seg.parts:
            area = float(seg.mesh.area_faces[part.face_indices].sum())
            if len(part.face_indices) < p.min_part_faces or area < p.min_part_area_frac * total_area:
                skipped.append({"id": part.id, "reason": "too small",
                                "n_faces": int(len(part.face_indices))})
                continue
            s = _sample(seg, part.face_indices, p, part.id, part.concavity)
            if s is None:
                skipped.append({"id": part.id, "reason": "degenerate",
                                "n_faces": int(len(part.face_indices))})
            else:
                samples.append(s)
    return samples, skipped


# ------------------------------------------------------------------ stage 3
def fit_parts(seg: Segmentation, samples: Sequence[PartSample], fitter: PrimitiveFitter,
              params: PipelineParams, skipped: List[Dict]) -> List[PartFit]:
    """One ``fit_batch`` call; map results to the input frame and score them."""
    if not samples:
        return []
    t0 = time.time()
    raw = fitter.fit_batch(list(samples))
    dt = (time.time() - t0) / len(samples)
    if len(raw) != len(samples):
        raise RuntimeError(f"fit_batch returned {len(raw)} results for {len(samples)} samples")
    out = []
    for s, sq_f in zip(samples, raw):
        if sq_f is None:
            skipped.append({"id": s.part_id, "reason": "fitter returned None"})
            continue
        if not isinstance(sq_f, Superquadric):
            raise TypeError(f"fitter returned {type(sq_f).__name__}, expected Superquadric")
        if not all(np.all(np.isfinite(v)) for v in
                   (sq_f.eps, sq_f.scale, sq_f.rotation, sq_f.translation)):
            skipped.append({"id": s.part_id, "reason": "fitter returned non-finite values"})
            continue
        sq_m = s.frame.sq_from_frame(sq_f)
        ch = chamfer(s.points_mesh_frame(),
                     sq_m.sample_surface(params.error_samples, seed=params.seed, n_lat=32, n_lon=64))
        out.append(PartFit(sample=s, sq=sq_m.transformed(1.0 / seg.norm_scale, offset=seg.norm_center),
                           sq_mesh=sq_m, chamfer=ch / seg.norm_scale,
                           chamfer_rel=ch / max(s.diag, 1e-12), fit_seconds=dt))
    return out


# ------------------------------------------------------------------ stage 4
def split_refine(seg: Segmentation, fits: List[PartFit], fitter: PrimitiveFitter,
                 params: PipelineParams, skipped: List[Dict],
                 log: Callable[[str], None] = print) -> List[PartFit]:
    """Split-only refinement, breadth first (one fit_batch per level). No merging."""
    p = params
    next_id = max([f.sample.part_id for f in fits] + [pt.id for pt in seg.parts] + [-1]) + 1
    final: List[PartFit] = []
    frontier = list(fits)
    while frontier:
        groups: List[Tuple[PartFit, List[PartSample]]] = []
        for f in frontier:
            s = f.sample
            if s.depth >= p.split_max_depth or f.chamfer_rel <= p.split_chamfer_rel:
                final.append(f)
                continue
            IA, IB = seg.split(s.face_indices)
            if min(len(IA), len(IB)) < p.min_part_faces:
                final.append(f)
                continue
            kids = []
            for I in (IA, IB):
                kids.append(_sample(seg, I, p, next_id, depth=s.depth + 1, parent=s.part_id))
                next_id += 1
            if any(k is None for k in kids):
                final.append(f)
                continue
            groups.append((f, kids))
        if not groups:
            break
        child_fits = fit_parts(seg, [k for _, ks in groups for k in ks], fitter, p, skipped)
        by_id = {cf.sample.part_id: cf for cf in child_fits}
        frontier = []
        for f, kids in groups:
            cfs = [by_id.get(k.part_id) for k in kids]
            if any(cf is None for cf in cfs):
                final.append(f)
                continue
            area = np.array([cf.sample.area for cf in cfs])
            err = float(np.sum(area * [cf.chamfer for cf in cfs]) / max(area.sum(), 1e-12))
            if err <= (1.0 - p.split_min_gain) * f.chamfer:
                log(f"  part {f.sample.part_id}: split -> {[k.part_id for k in kids]} "
                    f"(chamfer {f.chamfer:.4g} -> {err:.4g})")
                frontier.extend(cfs)
            else:
                final.append(f)
    return sorted(final, key=lambda f: f.sample.part_id)


# ---------------------------------------------------------------- evaluation
def evaluate(result: PipelineResult, n_surface: int = 30000, n_volume: int = 100000,
             seed: int = 0) -> Dict:
    """Chamfer between the mesh and the union of primitive surfaces (original
    units and relative to the bbox diagonal); volumetric IoU if watertight."""
    seg = result.segmentation
    if not result.fits:
        return {"n_primitives": 0}
    mesh = seg.mesh
    m_pts, _ = trimesh.sample.sample_surface(mesh, n_surface, seed=seed)
    meshes = [f.sq_mesh.to_mesh(32, 64) for f in result.fits]
    areas = np.array([m.area for m in meshes])
    counts = np.maximum((areas / areas.sum() * n_surface).astype(int), 50)
    sq_pts = np.concatenate([np.asarray(trimesh.sample.sample_surface(m, c, seed=seed)[0])
                             for m, c in zip(meshes, counts)])
    ch = chamfer(np.asarray(m_pts), sq_pts)
    out = {"n_primitives": len(result.fits), "chamfer": ch / seg.norm_scale,
           "chamfer_rel": ch / float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0]))}
    if mesh.is_watertight:
        rng = np.random.default_rng(seed)
        lo, hi = mesh.bounds
        pad = 0.05 * (hi - lo)
        q = rng.uniform(lo - pad, hi + pad, size=(n_volume, 3))
        in_mesh = mesh.contains(q)
        in_sq = np.zeros(n_volume, bool)
        for f in result.fits:
            in_sq |= f.sq_mesh.contains(q)
        out["iou"] = float(np.logical_and(in_mesh, in_sq).sum()
                           / max(np.logical_or(in_mesh, in_sq).sum(), 1))
    return out


# ------------------------------------------------------------------- driver
def run_pipeline(mesh: trimesh.Trimesh, segmenter, fitter: Optional[PrimitiveFitter],
                 params: Optional[PipelineParams] = None, compute_metrics: bool = True,
                 log: Callable[[str], None] = print) -> PipelineResult:
    """Full run. With ``fitter=None`` it stops after stage 2 (segmentation +
    part samples only), which is what you need to build fitter inputs."""
    p = (params or PipelineParams()).resolved(fitter)
    t0 = time.time()
    log("[1/4] segmenting with LCD convex decomposition ...")
    seg = segmenter.segment(mesh)
    t1 = time.time()
    log(f"      {len(seg.parts)} parts in {t1 - t0:.1f}s")

    log(f"[2/4] sampling parts ({p.n_points} pts, mode={p.point_mode}, frame={p.frame}) ...")
    samples, skipped = prepare_parts(seg, p)
    t2 = time.time()
    result = PipelineResult(segmentation=seg, samples=samples, fits=[], skipped=skipped, params=p)
    result.timings = {"segmentation_s": t1 - t0, "sampling_s": t2 - t1}
    if fitter is None:
        log("      no fitter given; stopping after sampling")
        return result

    log(f"[3/4] fitting {len(samples)} parts with {type(fitter).__name__} ...")
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        fits = fit_parts(seg, samples, fitter, p, skipped)
        t3 = time.time()
        if p.split_refine:
            log("[4/4] split-only refinement ...")
            fits = split_refine(seg, fits, fitter, p, skipped, log=log)
    t4 = time.time()
    result.fits = fits
    log(f"      {len(fits)} superquadrics ({len(skipped)} parts skipped)")
    if compute_metrics:
        result.metrics = evaluate(result)
    result.timings.update({"fitting_s": t3 - t2, "refine_s": t4 - t3, "total_s": time.time() - t0})
    return result
