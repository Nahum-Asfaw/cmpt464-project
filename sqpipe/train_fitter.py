#!/usr/bin/env python
"""Train sqpipe's neural superquadric fitter (self-supervised: no labels needed).

1. Build part samples with your pipeline, once per training mesh. This writes
   ``<name>_part_samples.npz`` (and a ``<name>_segmentation.json`` that records the
   n_points / frame / point_mode used):

       python -m sqpipe segment mesh.obj --out data/parts --lcd-root $LCD_ROOT \\
           --n-points 1024 --frame pca --point-mode surface+cap

2. Train:

       python scripts/train_fitter.py --data data/parts --out net.pt

   ``--synthetic N`` adds N random superquadric point clouds (handy for a first
   run and as a sanity check); use it alone to smoke-test the whole thing.

3. Use it:  --fitter sqpipe/neural_fitter.py:MyNetFitter --fitter-kwargs '{"weights": "net.pt"}'

Validation parts come from held-out *meshes* when there are several files, so the
reported numbers measure generalization to unseen shapes. At the end the script
scores the net and ``PCABaselineFitter`` with the same Chamfer measure the
pipeline uses (canonical frame, 2000 primitive samples).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sqpipe.fitter import PCABaselineFitter                                  # noqa: E402
from sqpipe.neural_fitter import MyNetFitter, SQNet, sq_loss                 # noqa: E402
from sqpipe.part_samples import CanonicalFrame, PartSample, make_frame       # noqa: E402
from sqpipe.pipeline import chamfer                                          # noqa: E402
from sqpipe.superquadric import Superquadric                                 # noqa: E402


# --------------------------------------------------------------------- data
def find_npz(items):
    out = []
    for it in items:
        if os.path.isdir(it):
            out += sorted(glob.glob(os.path.join(it, "**", "*_part_samples.npz"), recursive=True))
        else:
            out += sorted(glob.glob(it))
    return out


def sidecar_meta(npz_path):
    j = npz_path.replace("_part_samples.npz", "_segmentation.json")
    if os.path.isfile(j):
        with open(j) as fh:
            pp = json.load(fh).get("pipeline_params") or {}
        return {k: pp.get(k) for k in ("n_points", "frame", "point_mode") if pp.get(k)}
    return {}


def load_files(paths):
    P, N, C, G, metas = [], [], [], [], []
    for g, path in enumerate(paths):
        d = np.load(path)
        P.append(d["points"].astype(np.float32))
        N.append(d["normals"].astype(np.float32))
        C.append(d["is_cap"].astype(bool))
        G += [g] * len(d["points"])
        metas.append(sidecar_meta(path))
    return np.concatenate(P), np.concatenate(N), np.concatenate(C), np.array(G), metas


def synthetic_parts(n, n_points, seed):
    """n random superquadric surfaces, sampled and canonicalized like a real part (pca frame)."""
    rng = np.random.default_rng(seed)
    P, Nn = [], []
    for _ in range(n):
        sq = Superquadric(rng.uniform(0.15, 1.85, 2), np.exp(rng.uniform(np.log(0.15), np.log(1.0), 3)),
                          Rotation.random(random_state=int(rng.integers(1 << 31))).as_matrix(),
                          rng.uniform(-0.1, 0.1, 3))
        mesh = sq.to_mesh(32, 64)
        pts, fi = trimesh.sample.sample_surface(mesh, n_points, seed=int(rng.integers(1 << 31)))
        fr = make_frame(np.asarray(pts), "pca")
        P.append(fr.to_frame(pts))
        Nn.append(fr.rotate_to_frame(mesh.face_normals[fi]))
    return (np.stack(P).astype(np.float32), np.stack(Nn).astype(np.float32),
            np.zeros((n, n_points), bool))


# --------------------------------------------------------------- evaluation
def canonical_chamfer(fitter, pts, nrm, cap, k=150, seed=0):
    """Mean pipeline-style Chamfer of ``fitter`` on k parts (canonical frame)."""
    idx = np.random.default_rng(seed).permutation(len(pts))[:k]
    samples = [PartSample(part_id=int(i), face_indices=np.arange(3), points=pts[i].astype(np.float64),
                          normals=nrm[i].astype(np.float64), is_cap=cap[i], frame=CanonicalFrame(),
                          diag=1.0, area=1.0) for i in idx]
    fits = fitter.fit_batch(samples)
    vals = [chamfer(s.points, q.sample_surface(2000, seed=0, n_lat=32, n_lon=64))
            for s, q in zip(samples, fits) if q is not None]
    return float(np.mean(vals)), len(samples) - len(vals)


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="*", default=[], help="*_part_samples.npz files or directories of them")
    ap.add_argument("--synthetic", type=int, default=0, help="add N random superquadric parts")
    ap.add_argument("--n-points", type=int, default=1024, help="only used for --synthetic-only runs")
    ap.add_argument("--frame", default="pca")
    ap.add_argument("--point-mode", default="surface+cap")
    ap.add_argument("--out", default="net.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--cap-weight", type=float, default=1.0)
    ap.add_argument("--rad-weight", type=float, default=0.5)
    ap.add_argument("--jitter", type=float, default=0.003, help="gaussian noise added to input points")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # ---- load data
    P = N = C = G = None
    frame, point_mode, n_points = a.frame, a.point_mode, a.n_points
    files = find_npz(a.data)
    if files:
        P, N, C, G, metas = load_files(files)
        n_points = P.shape[1]
        opts = {"frame": frame, "point_mode": point_mode}
        for key in opts:
            seen = {m[key] for m in metas if key in m}
            if len(seen) > 1:
                sys.exit(f"files disagree on {key}: {seen}")
            if seen:
                val = next(iter(seen))
                if val != opts[key]:
                    print(f"note: data was built with {key}={val}; using that instead of {opts[key]}")
                opts[key] = val
        frame, point_mode = opts["frame"], opts["point_mode"]
        print(f"loaded {len(P)} parts from {len(files)} file(s), {n_points} points each")
    if a.synthetic:
        t0 = time.time()
        sp, sn, sc = synthetic_parts(a.synthetic, n_points, a.seed)
        print(f"generated {a.synthetic} synthetic parts in {time.time() - t0:.0f}s")
        if P is None:
            P, N, C, G = sp, sn, sc, np.arange(len(sp))
        else:
            G = np.concatenate([G, G.max() + 1 + np.arange(len(sp))])
            P, N, C = np.concatenate([P, sp]), np.concatenate([N, sn]), np.concatenate([C, sc])
    if P is None:
        sys.exit("no data: pass --data and/or --synthetic")

    # ---- split by mesh (group) so validation measures generalization
    groups = np.unique(G)
    if len(groups) >= 3:
        val_groups = rng.choice(groups, max(1, int(round(a.val_frac * len(groups)))), replace=False)
        is_val = np.isin(G, val_groups)
    else:
        is_val = rng.random(len(P)) < a.val_frac
    tr, va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"train parts: {len(tr)}   val parts: {len(va)}")
    T = lambda x: torch.tensor(x[...])
    Pt, Nt, Ct = T(P), T(N), T(C)

    net = SQNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, int(np.ceil(len(tr) / a.batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch,
                                                pct_start=0.1)
    cfg = {"net": net.cfg, "n_points": int(n_points), "frame": frame, "point_mode": point_mode}
    kw = dict(cap_weight=a.cap_weight, rad_weight=a.rad_weight)

    def save(path):
        torch.save({"state_dict": net.state_dict(), "config": cfg}, path)

    def val_chamfer():
        net.eval()
        vals = []
        with torch.no_grad():
            for i in range(0, len(va), 128):
                b = va[i:i + 128]
                p, n_, c = Pt[b].to(dev), Nt[b].to(dev), Ct[b].to(dev)
                _, d = sq_loss(p, c, *net(p, n_, c), **kw)
                vals.append(d["chamfer"] * len(b))
        net.train()
        return float(np.sum(vals) / len(va)) if len(va) else float("nan")

    # ---- train
    best = float("inf")
    for ep in range(a.epochs):
        t0, run = time.time(), []
        perm = rng.permutation(tr)
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            p, n_, c = Pt[b].to(dev), Nt[b].to(dev), Ct[b].to(dev)
            if a.jitter > 0:
                p = p + a.jitter * torch.randn_like(p)
            loss, _ = sq_loss(p, c, *net(p, n_, c), **kw)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            run.append(loss.item())
        v = val_chamfer()
        flag = ""
        if v < best:
            best, flag = v, "  *saved*"
            save(a.out)
        print(f"epoch {ep + 1:3d}/{a.epochs}  train loss {np.mean(run):.4f}  val chamfer {v:.4f}"
              f"  ({time.time() - t0:.0f}s){flag}")
    print(f"best val chamfer {best:.4f} -> {a.out}")

    # ---- compare with the placeholder baseline, on held-out parts, with the pipeline's own measure
    vi = va if len(va) else tr
    trained = MyNetFitter(weights=a.out, device="cpu")
    for name, f in (("PCABaselineFitter", PCABaselineFitter()), ("trained net", trained)):
        c, skipped = canonical_chamfer(f, P[vi], N[vi], C[vi])
        print(f"  {name:18s} chamfer {c:.4f}  (~{0.5 * c:.4f} relative to part diagonal)  skipped {skipped}")


if __name__ == "__main__":
    main()
