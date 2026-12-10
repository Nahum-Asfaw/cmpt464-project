"""Command line.

    # stages 1-2: segment + build fitter inputs (no fitting)
    python -m sqpipe segment mesh.obj --out out/ --ckpt model_convexdecomp.ckpt

    # stages 1-4: plug in your fitter
    python -m sqpipe run mesh.obj --out out/ --ckpt model_convexdecomp.ckpt \\
        --fitter my_pkg.fitters:MyNetFitter --fitter-kwargs '{"ckpt": "net.pt"}' --split-refine

``--debug-segmenter`` swaps the learned LCD features for a CPU geometric
stand-in (same LCD decomposition) so you can test without a GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .export import save_result, save_segmentation
from .fitter import PCABaselineFitter, load_fitter
from .pipeline import PipelineParams, run_pipeline
from .segmentation import (ConvexDecompSegmenter, GeometricDebugSegmenter, SegmentationParams,
                           load_mesh, watertight_remesh)


def _common(ap: argparse.ArgumentParser):
    ap.add_argument("mesh", help="input mesh (obj/ply/stl/off/glb/...)")
    ap.add_argument("--out", required=True, help="output directory")
    g = ap.add_argument_group("segmentation (LCD)")
    g.add_argument("--lcd-root", default=None,
                   help="clone of nv-tlabs/learning-convex-decomposition (default: $LCD_ROOT)")
    g.add_argument("--ckpt", default=None, help="LCD checkpoint (default: <lcd-root>/ckpt/model_convexdecomp.ckpt)")
    g.add_argument("--eps", type=float, default=0.10, help="LCD concavity threshold (lower = more parts)")
    g.add_argument("--max-parts", type=int, default=100)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--watertight", action="store_true", help="run LCD's watertight remesh first")
    g.add_argument("--debug-segmenter", action="store_true",
                   help="CPU geometric features instead of the LCD network (testing only)")
    g.add_argument("--lcd-opts", nargs="*", default=[], help="extra LCD config overrides KEY VALUE ...")
    s = ap.add_argument_group("part sampling")
    s.add_argument("--n-points", type=int, default=None, help="points per part (default: fitter's)")
    s.add_argument("--frame", choices=["pca", "centered", "mesh"], default=None)
    s.add_argument("--point-mode", choices=["surface+cap", "surface", "hull"], default=None)
    s.add_argument("--cap-tol", type=float, default=0.03)
    s.add_argument("--min-part-faces", type=int, default=8)


def _segmenter(args):
    sp = SegmentationParams(eps=args.eps, max_parts=args.max_parts, seed=args.seed)
    if args.debug_segmenter:
        return GeometricDebugSegmenter(args.lcd_root, sp)
    from .segmentation import resolve_lcd_root
    ckpt = args.ckpt or os.path.join(resolve_lcd_root(args.lcd_root), "ckpt", "model_convexdecomp.ckpt")
    return ConvexDecompSegmenter(ckpt, args.lcd_root, sp, config_overrides=args.lcd_opts)


def _load(args):
    mesh = load_mesh(args.mesh)
    if args.watertight:
        mesh = watertight_remesh(mesh, args.lcd_root)
    return mesh


def _params(args, **kw) -> PipelineParams:
    return PipelineParams(n_points=args.n_points, frame=args.frame, point_mode=args.point_mode,
                          cap_tol_rel=args.cap_tol, min_part_faces=args.min_part_faces, **kw)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sqpipe", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("segment", help="LCD segmentation + per-part fitter inputs (no fitting)")
    _common(a)

    b = sub.add_parser("run", help="full pipeline with a pluggable fitter")
    _common(b)
    b.add_argument("--fitter", default=None,
                   help="'module:Class' or 'file.py:Class' (PrimitiveFitter subclass); "
                        "default: the PCA placeholder")
    b.add_argument("--fitter-kwargs", default="{}", help="JSON dict passed to the fitter constructor")
    b.add_argument("--split-refine", action="store_true", help="bisect badly fitted parts (no merging)")
    b.add_argument("--split-chamfer", type=float, default=0.04, help="split if chamfer/part diag exceeds this")
    b.add_argument("--split-max-depth", type=int, default=2)
    b.add_argument("--split-min-gain", type=float, default=0.15)
    b.add_argument("--no-metrics", action="store_true")

    args = ap.parse_args(argv)
    stem = os.path.splitext(os.path.basename(args.mesh))[0]
    mesh = _load(args)
    segmenter = _segmenter(args)

    if args.cmd == "segment":
        res = run_pipeline(mesh, segmenter, None, _params(args), compute_metrics=False)
        paths = save_segmentation(res.segmentation, res.samples, args.out, stem,
                                  res.params, res.skipped)
    else:
        kwargs = json.loads(args.fitter_kwargs)
        fitter = load_fitter(args.fitter, kwargs) if args.fitter else PCABaselineFitter(**kwargs)
        params = _params(args, split_refine=args.split_refine,
                         split_chamfer_rel=args.split_chamfer,
                         split_max_depth=args.split_max_depth, split_min_gain=args.split_min_gain)
        res = run_pipeline(mesh, segmenter, fitter, params, compute_metrics=not args.no_metrics)
        if res.metrics:
            print("metrics:", json.dumps(res.metrics))
        paths = save_result(res, args.out, stem)
    for k, v in paths.items():
        print(f"{k:>18}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
