"""Learned superquadric fitter for sqpipe.

A PointNet-style encoder reads one part's samples (points, normals, cap flag)
and predicts a superquadric ``(eps, scale, rotation, translation)`` in the
sample's canonical frame. Training is self-supervised: the loss compares the
primitive's surface with the part's points, so no ground-truth primitives are
needed (see ``scripts/train_fitter.py``).

Use it from the pipeline with::

    python -m sqpipe run mesh.obj --out out/ --lcd-root ... \\
        --fitter sqpipe/neural_fitter.py:MyNetFitter \\
        --fitter-kwargs '{"weights": "net.pt"}' --split-refine

The imports are absolute (``sqpipe.*``) on purpose: ``load_fitter`` can load this
file by path, where relative imports would fail.
"""
from __future__ import annotations

import math
import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from sqpipe.fitter import PrimitiveFitter
from sqpipe.part_samples import stack_samples
from sqpipe.superquadric import Superquadric

EPS_MIN, EPS_MAX = 0.1, 1.9          # eps range; (0, 2] keeps the shape convex


# ----------------------------------------------------------------- utilities
def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """(P, 6) -> (P, 3, 3) proper rotations; columns are the local axes (Gram-Schmidt)."""
    a1, a2 = d6[:, :3], d6[:, 3:]
    b1 = Fn.normalize(a1, dim=-1)
    b2 = Fn.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def _fp(v: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """signed power sign(v) * |v|^e with a floor so gradients w.r.t. e stay finite."""
    return torch.sign(v) * v.abs().clamp_min(1e-6) ** e


# -------------------------------------------------------------------- model
class SQNet(nn.Module):
    """points/normals/cap flags (P, N, .) -> eps (P,2), scale (P,3), R (P,3,3), t (P,3).

    The bounding box of the input is used as a prior: scale = half-extent * a
    factor in (0.5, 1.5) and translation = box centre + a bounded offset. In the
    ``pca`` frame the box is axis-aligned, so the identity rotation is a good
    start and the network only has to learn corrections.
    """

    def __init__(self, width: int = 256, feat: int = 512):
        super().__init__()
        self.cfg = {"width": width, "feat": feat}
        self.point_mlp = nn.Sequential(
            nn.Linear(7, 128), nn.GELU(),
            nn.Linear(128, 256), nn.GELU(),
            nn.Linear(256, feat))
        self.head = nn.Sequential(
            nn.Linear(2 * feat + 3, width), nn.GELU(),
            nn.Linear(width, width), nn.GELU())
        self.out_eps = nn.Linear(width, 2)
        self.out_scale = nn.Linear(width, 3)
        self.out_rot = nn.Linear(width, 6)
        self.out_trans = nn.Linear(width, 3)
        with torch.no_grad():
            # start from the prior: eps = 1, scale = box half-extent, R = I, t = box centre
            for layer in (self.out_eps, self.out_scale, self.out_rot, self.out_trans):
                layer.weight.mul_(0.01)
                layer.bias.zero_()
            self.out_rot.bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))

    def forward(self, pts: torch.Tensor, nrm: torch.Tensor, cap: torch.Tensor):
        x = torch.cat([pts, nrm, cap.to(pts.dtype).unsqueeze(-1)], dim=-1)
        f = self.point_mlp(x)
        g = torch.cat([f.max(dim=1).values, f.mean(dim=1)], dim=-1)
        lo, hi = pts.amin(dim=1), pts.amax(dim=1)
        half, centre = 0.5 * (hi - lo), 0.5 * (hi + lo)
        z = self.head(torch.cat([g, half], dim=-1))
        eps = EPS_MIN + (EPS_MAX - EPS_MIN) * torch.sigmoid(self.out_eps(z))
        scale = (half * (0.5 + torch.sigmoid(self.out_scale(z)))).clamp_min(1e-3)
        R = rot6d_to_matrix(self.out_rot(z))
        t = centre + 0.5 * half * torch.tanh(self.out_trans(z))
        return eps, scale, R, t


# ------------------------------------------------- differentiable surface/loss
@torch.no_grad()
def _arclength_angles(fx: Callable, fy: Callable, lo: float, hi: float, n: int,
                      endpoint: bool, P: int, device, dtype, T: int = 384) -> torch.Tensor:
    """Per-sample angles (P, n) spaced uniformly in arc length along the planar
    curve (fx(t), fy(t)); the torch twin of ``superquadric._arclength_angles``.
    Uniform angles cluster at the corners of boxy shapes (small eps)."""
    t = torch.linspace(lo, hi, T, device=device, dtype=dtype).expand(P, T).contiguous()
    pts = torch.stack([fx(t), fy(t)], dim=-1)
    seg = (pts[:, 1:] - pts[:, :-1]).norm(dim=-1)
    s = torch.cat([seg.new_zeros(P, 1), seg.cumsum(1)], dim=1).contiguous()
    u = torch.linspace(0.0, 1.0, n + (0 if endpoint else 1), device=device, dtype=dtype)[:n]
    target = (u[None, :] * s[:, -1:]).contiguous()
    idx = torch.searchsorted(s, target).clamp(1, T - 1)
    s0, s1 = s.gather(1, idx - 1), s.gather(1, idx)
    t0, t1 = t.gather(1, idx - 1), t.gather(1, idx)
    w = ((target - s0) / (s1 - s0).clamp_min(1e-12)).clamp(0.0, 1.0)
    return t0 + w * (t1 - t0)


def sq_surface_points(eps: torch.Tensor, scale: torch.Tensor, R: torch.Tensor,
                      t: torch.Tensor, n_eta: int = 20, n_omega: int = 40) -> torch.Tensor:
    """(P, n_eta * n_omega, 3) points on each superquadric's surface, in the parent
    frame (p = R @ p_local + t). Angles are chosen without gradient (arc-length
    spaced); the surface evaluation itself is differentiable w.r.t. all parameters."""
    P = eps.shape[0]
    e1, e2 = eps[:, 0:1], eps[:, 1:2]
    a1, a2, a3 = scale[:, 0:1], scale[:, 1:2], scale[:, 2:3]
    with torch.no_grad():
        d1, d2, b1, b2, b3 = e1.detach(), e2.detach(), a1.detach(), a2.detach(), a3.detach()
        ar = torch.maximum(b1, b2)
        eta = _arclength_angles(lambda x: ar * _fp(torch.cos(x), d1),
                                lambda x: b3 * _fp(torch.sin(x), d1),
                                -math.pi / 2, math.pi / 2, n_eta, True, P, eps.device, eps.dtype)
        omega = _arclength_angles(lambda x: b1 * _fp(torch.cos(x), d2),
                                  lambda x: b2 * _fp(torch.sin(x), d2),
                                  -math.pi, math.pi, n_omega, False, P, eps.device, eps.dtype)
    ce = _fp(torch.cos(eta), e1)[:, :, None]
    se = _fp(torch.sin(eta), e1)[:, :, None]
    co = _fp(torch.cos(omega), e2)[:, None, :]
    so = _fp(torch.sin(omega), e2)[:, None, :]
    x = a1[:, :, None] * ce * co
    y = a2[:, :, None] * ce * so
    z = a3[:, :, None] * se.expand_as(x)
    local = torch.stack([x, y, z], dim=-1).reshape(P, -1, 3)
    return local @ R.transpose(1, 2) + t[:, None, :]


def radial_distance(pts, eps, scale, R, t) -> torch.Tensor:
    """|p_local| * |1 - F^(-e1/2)| per point (same as ``Superquadric.radial_distance``),
    evaluated in log space so small eps cannot overflow."""
    x = torch.einsum("pji,pnj->pni", R, pts - t[:, None, :])        # R^T (p - t)
    lq = torch.log((x.abs() / scale[:, None, :]).clamp_min(1e-6))
    e1, e2 = eps[:, 0, None], eps[:, 1, None]
    l_xy = torch.logsumexp(torch.stack([2.0 / e2 * lq[..., 0], 2.0 / e2 * lq[..., 1]]), dim=0)
    l_F = torch.logsumexp(torch.stack([e2 / e1 * l_xy, 2.0 / e1 * lq[..., 2]]), dim=0)
    l_F = l_F.clamp(-14.0, 14.0)
    return (x.norm(dim=-1) * (1.0 - torch.exp(-0.5 * e1 * l_F)).abs()).clamp_max(2.0)


def _pairwise_dist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d2 = (a * a).sum(-1)[:, :, None] + (b * b).sum(-1)[:, None, :] - 2.0 * a @ b.transpose(1, 2)
    return torch.sqrt(d2.clamp_min(0.0) + 1e-10)


def sq_loss(pts: torch.Tensor, cap: torch.Tensor, eps, scale, R, t,
            cap_weight: float = 1.0, rad_weight: float = 0.5,
            n_eta: int = 20, n_omega: int = 40) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Two-way Chamfer (the quantity ``pipeline.fit_parts`` reports) plus an
    auxiliary radial-distance term that gives useful gradients early on.
    Both are in the canonical frame (points lie in the unit ball)."""
    surf = sq_surface_points(eps, scale, R, t, n_eta, n_omega)
    D = _pairwise_dist(pts, surf)                                   # (P, N, M)
    w = torch.where(cap, torch.full_like(D[..., 0], cap_weight), torch.ones_like(D[..., 0]))
    l_ps = (D.min(dim=2).values * w).sum(1) / w.sum(1)              # data -> primitive
    l_sp = D.min(dim=1).values.mean(1)                              # primitive -> data
    chamfer = 0.5 * (l_ps + l_sp)
    l_rad = (radial_distance(pts, eps, scale, R, t) * w).sum(1) / w.sum(1)
    loss = (chamfer + rad_weight * l_rad).mean()
    return loss, {"chamfer": float(chamfer.detach().mean()), "radial": float(l_rad.detach().mean())}


# ------------------------------------------------------------------- fitter
class MyNetFitter(PrimitiveFitter):
    """Pipeline plug-in. ``weights`` (alias ``ckpt``) is a file written by
    ``scripts/train_fitter.py``. Without weights the network is untrained and only
    useful for testing the plumbing."""

    frame = "pca"
    n_points = 1024
    point_mode = "surface+cap"

    def __init__(self, weights: Optional[str] = None, ckpt: Optional[str] = None,
                 device: Optional[str] = None, max_batch: int = 256):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_batch = int(max_batch)
        weights = weights or ckpt
        cfg: Dict = {}
        state = None
        if weights is not None:
            blob = torch.load(weights, map_location="cpu", weights_only=True)
            state = blob.get("state_dict", blob)
            cfg = blob.get("config", {}) if isinstance(blob, dict) else {}
            # inputs at inference must look like the training inputs
            self.n_points = int(cfg.get("n_points", self.n_points))
            self.frame = cfg.get("frame", self.frame)
            self.point_mode = cfg.get("point_mode", self.point_mode)
        else:
            warnings.warn("MyNetFitter has no weights: the network is untrained.")
        self.net = SQNet(**cfg.get("net", {})).to(self.device)
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def fit_batch(self, samples: Sequence) -> List[Optional[Superquadric]]:
        out: List[Optional[Superquadric]] = []
        for i in range(0, len(samples), self.max_batch):
            chunk = samples[i:i + self.max_batch]
            pts, nrm, cap = (torch.as_tensor(a, device=self.device)
                             for a in stack_samples(list(chunk)))
            eps, scale, R, t = (o.double().cpu().numpy() for o in self.net(pts.float(), nrm.float(), cap))
            for k in range(len(chunk)):
                vals = (eps[k], scale[k], R[k], t[k])
                if all(np.isfinite(v).all() for v in vals):
                    out.append(Superquadric(eps=eps[k], scale=scale[k], rotation=R[k], translation=t[k]))
                else:
                    out.append(None)        # pipeline records it as skipped
        return out
