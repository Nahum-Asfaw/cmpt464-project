"""Tests for sqpipe.neural_fitter against the real sqpipe interfaces (CPU only)."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sqpipe import PrimitiveFitter, Superquadric, load_fitter, sample_part
from sqpipe.neural_fitter import (MyNetFitter, SQNet, radial_distance, rot6d_to_matrix,
                                  sq_loss, sq_surface_points)
from sqpipe.part_samples import PartSample, CanonicalFrame, make_frame
from sqpipe.pipeline import fit_parts, PipelineParams


def _random_params(P, rng):
    eps = torch.tensor(rng.uniform(0.15, 1.85, (P, 2)), dtype=torch.float32)
    scale = torch.tensor(rng.uniform(0.2, 1.0, (P, 3)), dtype=torch.float32)
    R = torch.tensor(Rotation.random(P, random_state=1).as_matrix(), dtype=torch.float32)
    t = torch.tensor(rng.uniform(-0.3, 0.3, (P, 3)), dtype=torch.float32)
    return eps, scale, R, t


def _synthetic_partsample(sq: Superquadric, n=1024, seed=0) -> PartSample:
    mesh = sq.to_mesh(32, 64)
    pts, fi = trimesh.sample.sample_surface(mesh, n, seed=seed)
    nrm = mesh.face_normals[fi]
    fr = make_frame(np.asarray(pts), "pca")
    return PartSample(part_id=0, face_indices=np.arange(3), points=fr.to_frame(pts),
                      normals=fr.rotate_to_frame(nrm), is_cap=np.zeros(n, bool), frame=fr,
                      diag=float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])), area=float(mesh.area))


def test_rot6d_is_a_proper_rotation():
    R = rot6d_to_matrix(torch.randn(32, 6))
    I = torch.eye(3).expand(32, 3, 3)
    assert torch.allclose(R @ R.transpose(1, 2), I, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(32), atol=1e-5)


def test_surface_points_satisfy_the_repo_implicit_function():
    """The torch parametrization must match Superquadric.implicit (F = 1 on the surface)."""
    rng = np.random.default_rng(0)
    eps, scale, R, t = _random_params(8, rng)
    surf = sq_surface_points(eps, scale, R, t).detach().numpy().astype(np.float64)
    for i in range(8):
        sq = Superquadric(eps[i].numpy(), scale[i].numpy(), R[i].numpy(), t[i].numpy())
        F = sq.implicit(surf[i])
        assert np.abs(F - 1.0).max() < 5e-3, (i, eps[i].numpy(), np.abs(F - 1.0).max())


def test_radial_distance_matches_repo():
    rng = np.random.default_rng(1)
    eps, scale, R, t = _random_params(4, rng)
    pts = torch.tensor(rng.normal(0, 0.6, (4, 200, 3)), dtype=torch.float32)
    mine = radial_distance(pts, eps, scale, R, t).numpy()
    for i in range(4):
        sq = Superquadric(eps[i].numpy(), scale[i].numpy(), R[i].numpy(), t[i].numpy())
        ref = np.minimum(sq.radial_distance(pts[i].numpy().astype(np.float64)), 2.0)
        assert np.allclose(mine[i], ref, rtol=1e-2, atol=1e-3)


def test_loss_prefers_the_true_primitive():
    sq = Superquadric((0.4, 0.8), (0.9, 0.5, 0.3), Rotation.from_euler("z", 0.4).as_matrix(), (0.05, 0, 0))
    s = _synthetic_partsample(sq)
    pts = torch.tensor(s.points[None], dtype=torch.float32)
    cap = torch.zeros(1, 1024, dtype=torch.bool)
    good = s.frame.sq_to_frame(sq)
    args = lambda q, k=1.0: tuple(torch.tensor(a, dtype=torch.float32)[None] for a in
                                  (q.eps, q.scale * k, q.rotation, q.translation))
    l_good, d_good = sq_loss(pts, cap, *args(good))
    l_bad, _ = sq_loss(pts, cap, *args(good, 1.6))
    # a perfect primitive still scores ~0.04 at 1024 data points / 800 surface samples
    # (sampling noise floor; it shrinks as the sampling gets denser)
    assert d_good["chamfer"] < 0.06
    assert l_bad.item() > 1.5 * l_good.item()


def test_network_output_ranges_and_gradients():
    net = SQNet()
    pts = torch.randn(4, 256, 3) * 0.4
    eps, scale, R, t = net(pts, torch.randn(4, 256, 3), torch.zeros(4, 256, dtype=torch.bool))
    assert eps.shape == (4, 2) and scale.shape == (4, 3) and R.shape == (4, 3, 3) and t.shape == (4, 3)
    assert (eps >= 0.1).all() and (eps <= 1.9).all() and (scale > 0).all()
    loss, _ = sq_loss(pts, torch.zeros(4, 256, dtype=torch.bool), eps, scale, R, t)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_training_reaches_the_noise_floor_of_the_true_primitives():
    """On a small set, the network should fit about as well as the ground-truth
    primitives do (both are limited by point-sampling noise)."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    samples, truths = [], []
    for i in range(12):
        sq = Superquadric(rng.uniform(0.2, 1.7, 2), rng.uniform(0.3, 1.0, 3),
                          Rotation.random(random_state=i).as_matrix(), rng.uniform(-.1, .1, 3))
        s = _synthetic_partsample(sq, 512, seed=i)
        samples.append(s)
        truths.append(s.frame.sq_to_frame(sq))
    pts = torch.tensor(np.stack([s.points for s in samples]), dtype=torch.float32)
    nrm = torch.tensor(np.stack([s.normals for s in samples]), dtype=torch.float32)
    cap = torch.zeros(12, 512, dtype=torch.bool)
    true_args = [torch.tensor(np.stack(x), dtype=torch.float32) for x in
                 zip(*[(q.eps, q.scale, q.rotation, q.translation) for q in truths])]
    kw = dict(n_eta=12, n_omega=24)
    _, d_true = sq_loss(pts, cap, *true_args, **kw)

    net = SQNet()
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    first = None
    for step in range(120):
        loss, d = sq_loss(pts, cap, *net(pts, nrm, cap), **kw)
        opt.zero_grad(); loss.backward(); opt.step()
        first = loss.item() if first is None else first
    assert loss.item() < first
    assert d["chamfer"] < 1.25 * d_true["chamfer"], (d["chamfer"], d_true["chamfer"])


def test_fitter_interface_checkpoint_and_pipeline(tmp_path):
    # real PartSamples (with caps) from an open half of a cylinder
    mesh = trimesh.creation.cylinder(radius=0.4, height=1.0, sections=48)
    keep = np.flatnonzero(mesh.triangles_center[:, 0] > -0.05)
    samples = [sample_part(mesh, keep, n_points=1024, mode="surface+cap", frame="pca", seed=s, part_id=s)
               for s in range(3)]
    assert all(s is not None for s in samples) and samples[0].is_cap.any()

    # save a checkpoint in the format train_fitter.py writes, then load it the way the CLI does
    net = SQNet()
    ck = tmp_path / "net.pt"
    torch.save({"state_dict": net.state_dict(),
                "config": {"net": net.cfg, "n_points": 1024, "frame": "pca", "point_mode": "surface+cap"}}, ck)
    path = os.path.join(os.path.dirname(__file__), "..", "sqpipe", "neural_fitter.py")
    fitter = load_fitter(f"{path}:MyNetFitter", {"weights": str(ck), "device": "cpu"})
    assert isinstance(fitter, PrimitiveFitter)
    assert (fitter.n_points, fitter.frame, fitter.point_mode) == (1024, "pca", "surface+cap")

    raw = fitter.fit_batch(samples)
    assert len(raw) == 3 and all(isinstance(q, Superquadric) for q in raw)

    # run through the real pipeline stage (mapping to input frame + chamfer scoring)
    seg = SimpleNamespace(norm_scale=2.0, norm_center=np.array([0.1, 0.2, 0.3]))
    skipped = []
    fits = fit_parts(seg, samples, fitter, PipelineParams(n_points=1024), skipped)
    assert len(fits) == 3 and not skipped
    assert all(np.isfinite(f.chamfer) and f.chamfer_rel > 0 for f in fits)
