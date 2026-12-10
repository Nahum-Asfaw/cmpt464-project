"""Template for plugging a neural superquadric fitter into sqpipe.

Run it (untrained weights, so the shapes are meaningless; this only checks the plumbing):

    python -m sqpipe run examples/table.obj --out out/ \\
        --fitter examples/neural_fitter_template.py:NeuralFitter \\
        --fitter-kwargs '{"device": "cpu"}'

Replace ``TinyPointNet`` with your network and load your weights in ``__init__``.
The output heads show one reasonable way to keep predictions valid:
eps -> sigmoid into [eps_min, eps_max], scale -> softplus, rotation -> 6D
(Zhou et al. 2019) + Gram-Schmidt, translation -> unconstrained (the sample
frame is centered and scaled into the unit ball).
"""
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sqpipe import PartSample, PrimitiveFitter, Superquadric, stack_samples


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """(B, 6) -> (B, 3, 3) rotation matrices whose columns are the local axes."""
    a1, a2 = x[:, :3], x[:, 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


class TinyPointNet(nn.Module):
    """Placeholder backbone: shared MLP over (xyz, normal, is_cap) + max-pool."""

    def __init__(self, in_dim: int = 7, width: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(),
                                 nn.Linear(128, width))
        self.head = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 2 + 3 + 6 + 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:          # (B, N, 7) -> (B, 14)
        return self.head(self.mlp(x).max(dim=1).values)


class NeuralFitter(PrimitiveFitter):
    frame = "pca"            # inputs centered, unit-ball scaled, principal axes aligned
    n_points = 1024
    point_mode = "surface+cap"

    def __init__(self, weights: Optional[str] = None, device: str = "cuda",
                 eps_range=(0.1, 1.9), batch_size: int = 64):
        self.device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
        self.net = TinyPointNet().to(self.device).eval()
        if weights:
            self.net.load_state_dict(torch.load(weights, map_location=self.device))
        self.eps_min, self.eps_max = eps_range
        self.batch_size = batch_size

    @torch.no_grad()
    def fit_batch(self, samples: List[PartSample]) -> List[Optional[Superquadric]]:
        out: List[Optional[Superquadric]] = []
        for i in range(0, len(samples), self.batch_size):
            chunk = samples[i:i + self.batch_size]
            pts, nrm, cap = stack_samples(chunk)                   # (B, N, 3), (B, N, 3), (B, N)
            x = torch.from_numpy(np.concatenate([pts, nrm, cap[..., None].astype(np.float32)], -1))
            y = self.net(x.to(self.device)).float()
            eps = self.eps_min + (self.eps_max - self.eps_min) * torch.sigmoid(y[:, 0:2])
            scale = F.softplus(y[:, 2:5]) + 1e-3
            rot = rot6d_to_matrix(y[:, 5:11])
            trans = y[:, 11:14]
            for e, a, R, t in zip(eps.cpu().numpy(), scale.cpu().numpy(),
                                  rot.cpu().numpy(), trans.cpu().numpy()):
                out.append(Superquadric(eps=e, scale=a, rotation=R, translation=t))
        return out
