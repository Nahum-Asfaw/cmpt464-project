"""The fitting hook: implement :class:`PrimitiveFitter` with your neural fitter.

Contract
--------
The pipeline hands your fitter a list of :class:`~sqpipe.part_samples.PartSample`
objects, one per part. Each has exactly ``n_points`` points, with:

* ``points``  (N, 3) float64, in the sample's canonical frame (see ``frame``)
* ``normals`` (N, 3) unit outward normals, same frame
* ``is_cap``  (N,) bool, True for convex-hull points covering the cut interface

``fit_batch`` must return one :class:`~sqpipe.superquadric.Superquadric` per
sample **in that same canonical frame** (or ``None`` to skip a part). The
pipeline maps it back to the input mesh's coordinates.

Class attributes tell the pipeline how to prepare the samples:

* ``frame``      - "pca" (default), "centered" or "mesh" (see part_samples.py)
* ``n_points``   - points per part (fixed, so samples stack into a batch)
* ``point_mode`` - "surface+cap" (default), "surface" or "hull"

Minimal neural example::

    class MyNetFitter(PrimitiveFitter):
        frame, n_points = "pca", 1024

        def __init__(self, ckpt, device="cuda"):
            self.net = load_my_net(ckpt).to(device).eval()
            self.device = device

        @torch.no_grad()
        def fit_batch(self, samples):
            pts, nrm, cap = stack_samples(samples)              # (P, N, 3) ...
            out = self.net(torch.from_numpy(pts).to(self.device))
            return [Superquadric(eps=e, scale=a, rotation=R, translation=t)
                    for e, a, R, t in zip(*(o.cpu().numpy() for o in out))]
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from abc import ABC
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .part_samples import PartSample
from .superquadric import Superquadric


class PrimitiveFitter(ABC):
    frame: str = "pca"
    n_points: int = 2048
    point_mode: str = "surface+cap"

    def fit(self, sample: PartSample) -> Optional[Superquadric]:
        """Fit one part. Override this *or* ``fit_batch``."""
        raise NotImplementedError

    def fit_batch(self, samples: Sequence[PartSample]) -> List[Optional[Superquadric]]:
        """Fit many parts at once. Default: calls ``fit`` on each."""
        if type(self).fit is PrimitiveFitter.fit:
            raise NotImplementedError(f"{type(self).__name__} must override fit or fit_batch")
        return [self.fit(s) for s in samples]


class PCABaselineFitter(PrimitiveFitter):
    """PLACEHOLDER, not a real fitter: a rounded box spanning the part's robust
    extent along its principal axes. Use it to exercise the pipeline and as the
    floor your neural fitter should beat."""

    frame = "pca"

    def __init__(self, eps: Sequence[float] = (0.5, 0.5), percentile: float = 1.0,
                 n_points: int = 2048):
        self.eps = tuple(float(e) for e in eps)
        self.percentile = float(percentile)
        self.n_points = int(n_points)

    def fit(self, sample: PartSample) -> Superquadric:
        lo = np.percentile(sample.points, self.percentile, axis=0)
        hi = np.percentile(sample.points, 100.0 - self.percentile, axis=0)
        return Superquadric(eps=self.eps, scale=np.maximum(0.5 * (hi - lo), 1e-3),
                            rotation=np.eye(3), translation=0.5 * (lo + hi))


def load_fitter(spec: str, kwargs: Optional[Dict[str, Any]] = None) -> PrimitiveFitter:
    """Instantiate a fitter from ``"package.module:ClassName"`` or
    ``"path/to/file.py:ClassName"`` with keyword arguments ``kwargs``."""
    if ":" not in spec:
        raise ValueError("fitter spec must look like 'module:Class' or 'file.py:Class'")
    mod_name, cls_name = spec.rsplit(":", 1)
    if mod_name.endswith(".py") or os.sep in mod_name:
        path = os.path.abspath(mod_name)
        name = f"_sqpipe_user_fitter_{abs(hash(path))}"
        spec_ = importlib.util.spec_from_file_location(name, path)
        if spec_ is None or spec_.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec_)
        sys.modules[name] = module
        spec_.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_name)
    cls = getattr(module, cls_name)
    fitter = cls(**(kwargs or {}))
    if not isinstance(fitter, PrimitiveFitter):
        raise TypeError(f"{spec} is not a sqpipe.PrimitiveFitter subclass")
    return fitter
