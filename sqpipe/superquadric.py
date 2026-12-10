"""Superquadric primitive: the output representation your fitter returns.

Conventions:

* ``eps = (e1, e2)``: e1 shapes the latitude / z profile, e2 the longitude /
  xy cross-section. eps in (0, 2] keeps the shape convex.
* ``scale = (a1, a2, a3)``: semi-axis lengths along the local x, y, z axes.
* ``rotation``: 3x3 matrix whose *columns* are the local axes in the parent
  frame, so ``p = R @ p_local + t``.

Inside-outside function in the local frame::

    F(x, y, z) = (|x/a1|^(2/e2) + |y/a2|^(2/e2))^(e2/e1) + |z/a3|^(2/e1)

F < 1 inside, F = 1 on the surface, F > 1 outside.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from scipy.special import beta as beta_fn


def signed_pow(x: np.ndarray, e: float) -> np.ndarray:
    return np.sign(x) * np.abs(x) ** e


def _arclength_angles(fx, fy, lo: float, hi: float, n: int, endpoint: bool) -> np.ndarray:
    """``n`` angles in [lo, hi] spaced roughly uniformly in arc length along the
    planar curve (fx(t), fy(t)). Uniform angles cluster badly for small eps."""
    dense = np.linspace(lo, hi, 8192)
    pts = np.stack([fx(dense), fy(dense)], axis=1)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    if s[-1] <= 0:
        return np.linspace(lo, hi, n, endpoint=endpoint)
    return np.interp(np.linspace(0.0, s[-1], n, endpoint=endpoint), s, dense)


@dataclass
class Superquadric:
    eps: np.ndarray
    scale: np.ndarray
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.eps = np.asarray(self.eps, dtype=np.float64).reshape(2)
        self.scale = np.asarray(self.scale, dtype=np.float64).reshape(3)
        self.rotation = np.asarray(self.rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.asarray(self.translation, dtype=np.float64).reshape(3)
        if np.any(self.scale <= 0) or np.any(self.eps <= 0):
            raise ValueError(f"scale and eps must be positive (scale={self.scale}, eps={self.eps})")

    # ------------------------------------------------------------- construction
    @classmethod
    def from_quaternion(cls, eps, scale, quat_xyzw, translation) -> "Superquadric":
        return cls(eps, scale, Rotation.from_quat(quat_xyzw).as_matrix(), translation)

    @property
    def quaternion_xyzw(self) -> np.ndarray:
        return Rotation.from_matrix(self.rotation).as_quat()

    @property
    def volume(self) -> float:
        """Closed-form volume (Jaklic et al. 2000)."""
        e1, e2 = self.eps
        a1, a2, a3 = self.scale
        return float(2.0 * a1 * a2 * a3 * e1 * e2
                     * beta_fn(e1 / 2.0 + 1.0, e1) * beta_fn(e2 / 2.0, e2 / 2.0))

    # ----------------------------------------------------------------- geometry
    def world_to_local(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - self.translation) @ self.rotation

    def local_to_world(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q, dtype=np.float64) @ self.rotation.T + self.translation

    def implicit(self, p: np.ndarray) -> np.ndarray:
        """Inside-outside function F at points (N, 3) of the parent frame."""
        q = np.abs(self.world_to_local(p))
        e1, e2 = self.eps
        a1, a2, a3 = self.scale
        xy = (q[:, 0] / a1) ** (2.0 / e2) + (q[:, 1] / a2) ** (2.0 / e2)
        return xy ** (e2 / e1) + (q[:, 2] / a3) ** (2.0 / e1)

    def radial_distance(self, p: np.ndarray) -> np.ndarray:
        """Radial distance |p_local| * |1 - F^(-e1/2)| (approximate Euclidean)."""
        q = self.world_to_local(p)
        F = np.maximum(self.implicit(p), 1e-12)
        return np.linalg.norm(q, axis=1) * np.abs(1.0 - F ** (-self.eps[0] / 2.0))

    def contains(self, p: np.ndarray) -> np.ndarray:
        return self.implicit(p) <= 1.0

    def transformed(self, scale_factor: float = 1.0, offset: Optional[np.ndarray] = None,
                    rotation: Optional[np.ndarray] = None) -> "Superquadric":
        """The same primitive after the similarity map p -> s * (Rg @ p) + offset."""
        Rg = np.eye(3) if rotation is None else np.asarray(rotation, dtype=np.float64)
        off = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
        return Superquadric(eps=self.eps.copy(), scale=self.scale * scale_factor,
                            rotation=Rg @ self.rotation,
                            translation=scale_factor * (Rg @ self.translation) + off)

    # ------------------------------------------------------------------ meshing
    def to_mesh(self, n_lat: int = 48, n_lon: int = 96) -> trimesh.Trimesh:
        """Closed triangle mesh (spherical product of two superellipses, angles
        spaced uniformly in arc length so boxy shapes stay sharp)."""
        e1, e2 = self.eps
        a1, a2, a3 = self.scale
        ar = max(a1, a2)
        eta = _arclength_angles(lambda t: ar * signed_pow(np.cos(t), e1),
                                lambda t: a3 * signed_pow(np.sin(t), e1),
                                -np.pi / 2, np.pi / 2, n_lat + 1, endpoint=True)
        omega = _arclength_angles(lambda t: a1 * signed_pow(np.cos(t), e2),
                                  lambda t: a2 * signed_pow(np.sin(t), e2),
                                  -np.pi, np.pi, n_lon, endpoint=False)
        ring_eta = eta[1:-1]
        ce = signed_pow(np.cos(ring_eta), e1)[:, None]
        se = signed_pow(np.sin(ring_eta), e1)[:, None]
        co = signed_pow(np.cos(omega), e2)[None, :]
        so = signed_pow(np.sin(omega), e2)[None, :]
        x, y = a1 * ce * co, a2 * ce * so
        z = a3 * np.broadcast_to(se, x.shape)
        V = np.concatenate([np.stack([x, y, z], -1).reshape(-1, 3),
                            [[0.0, 0.0, -a3]], [[0.0, 0.0, a3]]], axis=0)

        n_r = ring_eta.size
        ib, it = n_r * n_lon, n_r * n_lon + 1
        idx = np.arange(n_r * n_lon).reshape(n_r, n_lon)
        nxt = np.roll(idx, -1, axis=1)
        faces = []
        for i in range(n_r - 1):
            a, b, c, d = idx[i], nxt[i], nxt[i + 1], idx[i + 1]
            faces += [np.stack([a, b, c], 1), np.stack([a, c, d], 1)]
        faces.append(np.stack([np.full(n_lon, ib), nxt[0], idx[0]], 1))
        faces.append(np.stack([idx[-1], nxt[-1], np.full(n_lon, it)], 1))
        mesh = trimesh.Trimesh(self.local_to_world(V), np.concatenate(faces), process=True)
        if mesh.volume < 0:
            mesh.invert()
        return mesh

    def sample_surface(self, n: int, seed: Optional[int] = None,
                       n_lat: int = 48, n_lon: int = 96) -> np.ndarray:
        """Approximately area-uniform surface samples."""
        pts, _ = trimesh.sample.sample_surface(self.to_mesh(n_lat, n_lon), int(n), seed=seed)
        return np.asarray(pts)

    # ---------------------------------------------------------------- serialize
    def to_dict(self) -> Dict[str, Any]:
        with warnings.catch_warnings():   # gimbal-lock warning; euler is informational
            warnings.simplefilter("ignore", UserWarning)
            euler = Rotation.from_matrix(self.rotation).as_euler("ZYX")
        return {"eps": self.eps.tolist(), "scale": self.scale.tolist(),
                "rotation_matrix": self.rotation.tolist(),
                "quaternion_xyzw": self.quaternion_xyzw.tolist(),
                "euler_zyx": euler.tolist(), "translation": self.translation.tolist(),
                "volume": self.volume}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Superquadric":
        return cls(eps=d["eps"], scale=d["scale"],
                   rotation=d["rotation_matrix"], translation=d["translation"])
