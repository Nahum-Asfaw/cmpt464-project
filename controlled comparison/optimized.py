"""Bounded fitting of rounded boxes in the principal-axis frame."""
import numpy as np
from scipy.optimize import least_squares

from .fitter import PrimitiveFitter
from .superquadric import Superquadric


def fit_box(points, rng, max_nfev=60):
    """Return local half-extents and centre. With rng=None, use the percentile fit."""
    x = np.asarray(points, dtype=float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty array of finite 3D points")
    low, high = np.percentile(x, [1, 99], axis=0)
    half = np.maximum((high - low) / 2, 0.001)
    mid = (low + high) / 2
    if rng is None:
        return half, mid

    def params(u):
        return half * u[:3], mid + half * u[3:]

    def residual(u):
        # For both exponents 0.5 the implicit function reduces to a sum of fourth powers.
        axes, centre = params(u)
        y = x - centre
        F = np.maximum(((y / axes) ** 4).sum(1), 1e-12)
        return np.linalg.norm(y, axis=1) * (1 - F ** (-0.25))

    initial = np.r_[rng.uniform(0.6, 1.4, 3), rng.uniform(-0.3, 0.3, 3)]
    result = least_squares(
        residual, initial,
        bounds=([0.25] * 3 + [-0.8] * 3, [2] * 3 + [0.8] * 3),
        max_nfev=max_nfev,
    )
    return params(result.x)


class OptimizedBoxFitter(PrimitiveFitter):
    """Create one instance per mesh for a repeatable sequence of initializations."""
    n_points = 1024
    frame = "pca"
    point_mode = "surface+cap"

    def __init__(self, seed=0, max_nfev=60):
        if not isinstance(max_nfev, int) or max_nfev < 1:
            raise ValueError("max_nfev must be a positive integer")
        self.rng = np.random.default_rng(seed)
        self.max_nfev = max_nfev

    def fit(self, sample):
        size, centre = fit_box(sample.points, self.rng, self.max_nfev)
        return Superquadric(eps=(0.5, 0.5), scale=size, translation=centre)
