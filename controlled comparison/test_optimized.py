from types import SimpleNamespace
import numpy as np
import pytest
from sqpipe.fitter import load_fitter
from sqpipe.optimized import fit_box, OptimizedBoxFitter

def test_plugin_loads_and_is_repeatable():
    pts = np.random.default_rng(3).normal(size=(500, 3))
    a = load_fitter("sqpipe.optimized:OptimizedBoxFitter", {"seed": 2})
    b = OptimizedBoxFitter(seed=2)
    sample = SimpleNamespace(points=pts)
    x, y = a.fit(sample), b.fit(sample)
    np.testing.assert_allclose(x.scale, y.scale)
    np.testing.assert_allclose(x.translation, y.translation)
    assert np.all(x.scale > 0) and np.all(x.eps == 0.5)

def test_recover_known_rounded_box():
    x = np.random.default_rng(7).normal(size=(1024, 3))
    x /= np.linalg.norm(x, ord=4, axis=1, keepdims=True)
    size, shift = np.array([0.8, 0.6, 0.3]), np.array([0.1, 0.05, -0.1])
    s, t = fit_box(x*size + shift, np.random.default_rng(7))
    np.testing.assert_allclose(s, size, atol=1e-6)
    np.testing.assert_allclose(t, shift, atol=1e-6)

def test_rejects_invalid_input():
    with pytest.raises(ValueError):
        fit_box(np.array([[0, np.nan, 1]]), np.random.default_rng(0))
    with pytest.raises(ValueError):
        OptimizedBoxFitter(max_nfev=0)

def test_cached_percentile_fit_is_not_optimized():
    from experiments.compare import fit
    from sqpipe.fitter import PCABaselineFitter
    x = np.random.default_rng(1).normal(size=(1024, 3))
    data = dict(points=x[None], frame_scale=[1], frame_rotation=[np.eye(3)],
                frame_center=[np.zeros(3)], norm_scale=1, norm_center=np.zeros(3))
    a, _, t, _ = next(fit(data, None))
    box = PCABaselineFitter().fit(SimpleNamespace(points=x))
    np.testing.assert_allclose(a, box.scale)
    np.testing.assert_allclose(t, box.translation)
