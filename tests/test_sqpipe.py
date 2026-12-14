import os
import textwrap

import numpy as np
import pytest
import trimesh

from sqpipe import PCABaselineFitter, PrimitiveFitter, Superquadric, load_fitter
from sqpipe.export import load_part_samples, save_part_samples, save_result
from sqpipe.part_samples import FRAMES, make_frame, sample_part
from sqpipe.pipeline import PipelineParams, fit_parts
from sqpipe.segmentation import Part, Segmentation, SegmentationParams

HERE = os.path.dirname(__file__)
LCD_ROOT = os.environ.get("LCD_ROOT")


def rand_rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def same_sq(a: Superquadric, b: Superquadric, pts):
    return np.allclose(a.implicit(pts), b.implicit(pts), rtol=1e-6, atol=1e-8)


# ---------------------------------------------------------------- superquadric
def test_surface_samples_on_surface():
    rng = np.random.default_rng(0)
    sq = Superquadric([0.3, 1.4], [0.5, 0.3, 0.8], rand_rot(rng), [1, -2, 0.5])
    F = sq.implicit(sq.sample_surface(2000, seed=0))
    assert np.median(np.abs(F - 1)) < 0.02
    assert sq.to_mesh().is_watertight


def test_similarity_transform_maps_surface():
    rng = np.random.default_rng(1)
    sq = Superquadric([0.8, 0.5], [0.4, 0.2, 0.3], rand_rot(rng), [0.1, 0.2, 0.3])
    R, s, off = rand_rot(rng), 2.5, np.array([3.0, -1.0, 4.0])
    sq2 = sq.transformed(s, offset=off, rotation=R)
    p = rng.normal(size=(500, 3))
    assert np.allclose(sq.implicit(p), sq2.implicit(s * p @ R.T + off))


# ---------------------------------------------------------------------- frames
@pytest.mark.parametrize("kind", FRAMES)
def test_frame_roundtrip(kind):
    rng = np.random.default_rng(2)
    pts = rng.normal(size=(800, 3)) * [3, 1, 0.2] @ rand_rot(rng).T + [5, 5, 5]
    fr = make_frame(pts, kind)
    assert np.allclose(fr.from_frame(fr.to_frame(pts)), pts)
    if kind != "mesh":
        assert np.linalg.norm(fr.to_frame(pts), axis=1).max() == pytest.approx(1.0)
    if kind == "pca":
        assert np.linalg.det(fr.rotation) == pytest.approx(1.0)
        var = fr.to_frame(pts).var(0)
        assert var[0] >= var[1] >= var[2]
    sq = Superquadric([0.5, 1.0], [1, 2, 0.5], rand_rot(rng), [4, 5, 6])
    q = rng.normal(size=(300, 3)) * 3 + 5
    assert same_sq(fr.sq_from_frame(fr.sq_to_frame(sq)), sq, q)


# ------------------------------------------------------------------ part samples
def _two_box_mesh():
    a = trimesh.creation.box((1.0, 1.0, 1.0))
    b = trimesh.creation.box((1.0, 1.0, 1.0), trimesh.transformations.translation_matrix((0.9, 0, 0)))
    m = trimesh.boolean.union([a, b], engine="manifold")
    return trimesh.remesh.subdivide_to_size(m.vertices, m.faces, 0.1)


def test_sample_part_fixed_size_with_caps():
    v, f = _two_box_mesh()
    mesh = trimesh.Trimesh(v, f)
    left = np.flatnonzero(mesh.triangles_center[:, 0] < 0.3)   # open half of the union
    for mode in ("surface+cap", "surface", "hull"):
        s = sample_part(mesh, left, n_points=1000, mode=mode, frame="pca", seed=0)
        assert s.points.shape == (1000, 3) and s.normals.shape == (1000, 3)
        assert np.allclose(np.linalg.norm(s.normals, axis=1), 1, atol=1e-6)
    s = sample_part(mesh, left, n_points=1000, mode="surface+cap", seed=0)
    assert 0 < s.is_cap.sum() <= 500
    caps = s.points_mesh_frame()[s.is_cap]
    assert np.allclose(caps[:, 0], caps[:, 0].mean(), atol=0.06)      # cap = the cut plane x ~ 0.3
    out = s.normals[s.is_cap] @ s.frame.rotation.T                       # back to mesh frame
    assert np.all(out[:, 0] > 0.9)                                       # pointing +x (outward)


# -------------------------------------------------------- fitting stage hook
class OracleFitter(PrimitiveFitter):
    """Returns a known primitive, expressed in each sample's frame."""
    frame = "pca"

    def __init__(self, gt_mesh_frame):
        self.gt = gt_mesh_frame

    def fit(self, sample):
        return sample.frame.sq_to_frame(self.gt)


def _box_segmentation(center=(10.0, -3.0, 2.0), size=(4.0, 2.0, 1.0)):
    rng = np.random.default_rng(3)
    R = rand_rot(rng)
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = center
    mesh = trimesh.creation.box(size, T)
    mesh = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, 0.3))
    # emulate LCD normalization: mesh frame = (orig - c) * s
    c, s = mesh.bounds.mean(0), 1.8 / np.ptp(mesh.bounds, axis=0).max()
    mesh_n = trimesh.Trimesh((mesh.vertices - c) * s, mesh.faces)
    seg = Segmentation(mesh=mesh_n, norm_center=c, norm_scale=s,
                       parts=[Part(0, np.arange(len(mesh.faces)), 0.0)],
                       face_features=None, face_to_patch=None, pp_components=None,
                       patch_features=None, params=SegmentationParams())
    return seg, R, np.asarray(center), np.asarray(size)


def test_oracle_fit_maps_back_to_original_frame():
    seg, R, center, size = _box_segmentation()
    gt_orig = Superquadric([0.1, 0.1], size / 2, R, center)
    gt_mesh = gt_orig.transformed(seg.norm_scale, offset=-seg.norm_center * seg.norm_scale)
    p = PipelineParams().resolved(None)
    s = sample_part(seg.mesh, seg.parts[0].face_indices, 1024, frame="pca")
    skipped = []
    (fit,) = fit_parts(seg, [s], OracleFitter(gt_mesh), p, skipped)
    q = np.random.default_rng(4).normal(size=(500, 3)) * 2 + center
    assert same_sq(fit.sq, gt_orig, q)
    assert fit.chamfer_rel < 0.02 and not skipped      # floor = sampling noise


def test_pca_baseline_recovers_box():
    seg, R, center, size = _box_segmentation()
    s = sample_part(seg.mesh, seg.parts[0].face_indices, 4096, frame="pca", mode="surface")
    (fit,) = fit_parts(seg, [s], PCABaselineFitter(percentile=0.0), PipelineParams().resolved(None), [])
    assert np.allclose(fit.sq.translation, center, atol=0.05)
    assert np.allclose(np.sort(fit.sq.scale), np.sort(size / 2), atol=0.05)


def test_load_fitter_from_file(tmp_path):
    f = tmp_path / "myfit.py"
    f.write_text(textwrap.dedent("""
        from sqpipe import PrimitiveFitter, Superquadric
        class Unit(PrimitiveFitter):
            frame = "centered"
            def __init__(self, r=0.5):
                self.r = r
            def fit_batch(self, samples):
                return [Superquadric([1, 1], [self.r] * 3) for _ in samples]
    """))
    fitter = load_fitter(f"{f}:Unit", {"r": 0.7})
    assert fitter.r == 0.7 and fitter.frame == "centered"


def test_fitter_must_return_one_per_sample():
    seg, *_ = _box_segmentation()
    s = sample_part(seg.mesh, seg.parts[0].face_indices, 256)

    class Bad(PrimitiveFitter):
        def fit_batch(self, samples):
            return []
    with pytest.raises(RuntimeError):
        fit_parts(seg, [s], Bad(), PipelineParams().resolved(None), [])


# --------------------------------------------------------------- end to end
needs_lcd = pytest.mark.skipif(not LCD_ROOT, reason="set LCD_ROOT to a learning-convex-decomposition clone")


@needs_lcd
def test_end_to_end_debug_segmenter_split_only(tmp_path):
    from sqpipe import GeometricDebugSegmenter, load_mesh, run_pipeline
    mesh = load_mesh(os.path.join(HERE, "..", "examples", "table.obj"))
    segm = GeometricDebugSegmenter(LCD_ROOT, SegmentationParams(eps=0.3))
    params = PipelineParams(n_points=512, split_refine=True, split_chamfer_rel=0.0,
                            split_max_depth=1, split_min_gain=0.0)
    res = run_pipeline(mesh, segm, PCABaselineFitter(n_points=512), params, log=lambda *_: None)
    seg = res.segmentation
    assert res.samples and res.fits

    # no merging: every final face set lies inside exactly one LCD part, none overlap
    labels = seg.face_labels()
    seen = np.zeros(len(seg.mesh.faces), int)
    for f in res.fits:
        assert np.unique(labels[f.sample.face_indices]).size == 1
        seen[f.sample.face_indices] += 1
    assert seen.max() == 1
    assert len(res.fits) >= len(res.samples)
    assert any(f.sample.depth == 1 for f in res.fits)          # at least one split was kept

    paths = save_result(res, str(tmp_path), "table")
    back = load_part_samples(paths["samples_npz"])
    assert len(back) == len(res.samples)
    assert np.allclose(back[0].points_mesh_frame(), res.samples[0].points_mesh_frame(), atol=1e-5)
    for k in ("json_sq", "sq_ply", "sq_glb", "seg_ply", "final_seg_ply"):
        assert os.path.getsize(paths[k]) > 0


@needs_lcd
def test_segment_many_matches_segment_and_is_deterministic():
    """Parallel segmentation (spawned workers) must give the same parts as serial
    ``segment``, and repeated runs must agree (LCD samples via trimesh's global RNG)."""
    from sqpipe import GeometricDebugSegmenter, load_mesh
    mesh = load_mesh(os.path.join(HERE, "..", "examples", "lamp.obj"))
    segm = GeometricDebugSegmenter(LCD_ROOT, SegmentationParams(eps=0.05, max_parts=12,
                                                                concavity_samples=1000,
                                                                interior_samples=2000))
    a, b = segm.segment(mesh), segm.segment(mesh)
    assert np.array_equal(a.face_labels(), b.face_labels())
    assert [p.concavity for p in a.parts] == [p.concavity for p in b.parts]
    par = dict(segm.segment_many([("x", mesh), ("bad", os.path.join(HERE, "missing.obj"))], workers=2))
    assert isinstance(par["bad"], Exception)
    assert np.array_equal(par["x"].face_labels(), a.face_labels())
    assert [p.concavity for p in par["x"].parts] == [p.concavity for p in a.parts]
