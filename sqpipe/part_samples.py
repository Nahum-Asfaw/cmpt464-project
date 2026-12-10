"""Turn segmented parts (face sets) into fixed-size point clouds for a fitter.

A part cut out of a closed mesh is an *open* surface: the interface where it
met its neighbours has no faces. A primitive fitted to the open patch alone
tends to drift or shrink through the missing side. LCD parts are near-convex,
so the part's convex hull is a good stand-in for the missing interface. The
default mode ``surface+cap`` therefore draws:

* area-uniform samples of the part's own faces, and
* "cap" samples of the part's convex hull that lie farther than
  ``cap_tol_rel * part diagonal`` from the part's surface,

with the two counts proportional to their areas, so every sample has exactly
``n_points`` points. Other modes: ``surface`` (faces only) and ``hull``
(convex hull only). Every point carries an outward normal and an ``is_cap`` flag.

Each sample is expressed in a :class:`CanonicalFrame` chosen for the fitter:

* ``mesh``     - LCD's normalized mesh frame (whole mesh in [-0.9, 0.9]^3)
* ``centered`` - part bounding-box centre at the origin, scaled into the unit ball
* ``pca``      - ``centered`` plus rotation onto the part's principal axes
                 (x = largest variance, z = smallest; right-handed; signs fixed
                 by skewness so the frame is deterministic)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from .superquadric import Superquadric

POINT_MODES = ("surface+cap", "surface", "hull")
FRAMES = ("mesh", "centered", "pca")


# ------------------------------------------------------------------- frames
@dataclass
class CanonicalFrame:
    """Similarity frame: ``p_fit = R^T (p_mesh - center) / scale``."""
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    scale: float = 1.0
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))

    def to_frame(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, np.float64) - self.center) @ self.rotation / self.scale

    def from_frame(self, q: np.ndarray) -> np.ndarray:
        return self.scale * np.asarray(q, np.float64) @ self.rotation.T + self.center

    def rotate_to_frame(self, n: np.ndarray) -> np.ndarray:
        return np.asarray(n, np.float64) @ self.rotation

    def sq_from_frame(self, sq: Superquadric) -> Superquadric:
        """Map a primitive fitted in this frame back to the mesh frame."""
        return sq.transformed(self.scale, offset=self.center, rotation=self.rotation)

    def sq_to_frame(self, sq: Superquadric) -> Superquadric:
        Rt = self.rotation.T
        return sq.transformed(1.0 / self.scale, offset=-(Rt @ self.center) / self.scale,
                              rotation=Rt)


def make_frame(points: np.ndarray, kind: str) -> CanonicalFrame:
    if kind not in FRAMES:
        raise ValueError(f"frame must be one of {FRAMES}")
    if kind == "mesh":
        return CanonicalFrame()
    R = np.eye(3)
    if kind == "pca":
        c0 = points.mean(0)
        X = points - c0
        w, V = np.linalg.eigh(X.T @ X)
        R = V[:, np.argsort(w)[::-1]]                 # columns: largest -> smallest
        skew = ((X @ R) ** 3).sum(0)
        R = R * np.where(skew < 0, -1.0, 1.0)[None, :]
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
    local = points @ R
    center_local = 0.5 * (local.min(0) + local.max(0))   # bbox centre, density-insensitive
    center = R @ center_local
    radius = float(np.linalg.norm(local - center_local, axis=1).max())
    return CanonicalFrame(center=center, scale=max(radius, 1e-12), rotation=R)


# ------------------------------------------------------------------ samples
@dataclass
class PartSample:
    """What the fitter receives for one part. Arrays are in ``frame``."""
    part_id: int
    face_indices: np.ndarray            # faces of Segmentation.mesh
    points: np.ndarray                  # (N, 3)
    normals: np.ndarray                 # (N, 3) unit, outward
    is_cap: np.ndarray                  # (N,) True = convex-hull cap point
    frame: CanonicalFrame
    diag: float                         # part bbox diagonal, mesh frame
    area: float                         # part surface area, mesh frame
    concavity: float = float("nan")     # LCD concavity, mesh frame (NaN for split children)
    depth: int = 0
    parent: Optional[int] = None

    @property
    def n_points(self) -> int:
        return int(len(self.points))

    def points_mesh_frame(self) -> np.ndarray:
        return self.frame.from_frame(self.points)


def submesh_from_faces(mesh: trimesh.Trimesh, face_idx: np.ndarray) -> trimesh.Trimesh:
    f = np.asarray(mesh.faces)[np.asarray(face_idx, dtype=np.int64)]
    uniq, inv = np.unique(f.reshape(-1), return_inverse=True)
    return trimesh.Trimesh(np.asarray(mesh.vertices)[uniq], inv.reshape(-1, 3), process=False)


def _hull(sub: trimesh.Trimesh) -> Optional[trimesh.Trimesh]:
    try:
        if len(sub.vertices) < 4:
            return None
        h = sub.convex_hull
        return h if (len(h.faces) > 0 and h.area > 0) else None
    except Exception:                    # coplanar / degenerate parts
        return None


def _sample(mesh: trimesh.Trimesh, n: int, seed: int):
    pts, fi = trimesh.sample.sample_surface(mesh, int(n), seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals)[fi]


def sample_part(mesh: trimesh.Trimesh, face_idx: np.ndarray, n_points: int = 2048,
                mode: str = "surface+cap", frame: str = "pca", cap_tol_rel: float = 0.03,
                max_cap_ratio: float = 0.5, seed: int = 0, part_id: int = 0,
                concavity: float = float("nan"), depth: int = 0,
                parent: Optional[int] = None) -> Optional[PartSample]:
    """Exactly ``n_points`` points + normals for one part, or None if degenerate."""
    if mode not in POINT_MODES:
        raise ValueError(f"mode must be one of {POINT_MODES}")
    face_idx = np.asarray(face_idx, dtype=np.int64)
    sub = submesh_from_faces(mesh, face_idx)
    if sub.area <= 0:
        return None
    diag = float(np.linalg.norm(sub.bounds[1] - sub.bounds[0]))
    hull = _hull(sub)

    if mode == "hull" and hull is not None:
        pts, nrm = _sample(hull, n_points, seed)
        cap = np.ones(n_points, bool)
    elif mode == "surface" or hull is None:
        pts, nrm = _sample(sub, n_points, seed)
        cap = np.zeros(n_points, bool)
    else:
        # dense hull candidates; keep those away from the part's own surface
        n_cand = int(np.clip(4 * n_points * hull.area / sub.area, n_points, 20 * n_points))
        hp, hn = _sample(hull, n_cand, seed + 1)
        ref, _ = trimesh.sample.sample_surface(sub, max(4 * n_points, 8000), seed=seed + 2)
        d, _ = cKDTree(np.asarray(ref)).query(hp, workers=-1)
        far = d > cap_tol_rel * diag
        cap_area = hull.area * far.mean()
        n_cap = int(round(n_points * cap_area / (sub.area + cap_area)))
        n_cap = min(n_cap, int(max_cap_ratio * n_points), int(far.sum()))
        rng = np.random.default_rng(seed + 3)
        pick = rng.choice(np.flatnonzero(far), n_cap, replace=False) if n_cap > 0 else []
        sp, sn = _sample(sub, n_points - n_cap, seed)
        pts = np.concatenate([sp, hp[pick]])
        nrm = np.concatenate([sn, hn[pick]])
        cap = np.r_[np.zeros(len(sp), bool), np.ones(n_cap, bool)]

    fr = make_frame(pts, frame)
    return PartSample(part_id=part_id, face_indices=face_idx, points=fr.to_frame(pts),
                      normals=fr.rotate_to_frame(nrm), is_cap=cap, frame=fr, diag=diag,
                      area=float(sub.area), concavity=concavity, depth=depth, parent=parent)


def stack_samples(samples: List[PartSample]):
    """Batch helper for neural fitters: (P, N, 3) points, (P, N, 3) normals, (P, N) caps."""
    return (np.stack([s.points for s in samples]).astype(np.float32),
            np.stack([s.normals for s in samples]).astype(np.float32),
            np.stack([s.is_cap for s in samples]))
