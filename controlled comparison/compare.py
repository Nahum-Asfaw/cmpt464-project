"""Independent comparison using the sqpipe saved runs. Python 3, numpy, scipy."""

from pathlib import Path
import csv, json, sys
import numpy as np
from scipy.spatial import cKDTree
from sqpipe.optimized import fit_box


def read_mesh(path):
    # sqpipe's binary little-endian triangle PLY, xyz vertices and RGBA faces
    with open(path, "rb") as fh:
        for line in fh:
            if line.startswith(b"element vertex"):
                n = int(line.split()[-1])
            if line.startswith(b"end_header"):
                break
        v = np.fromfile(fh, "<f4", n * 3).reshape(n, 3).astype(float)
        f = np.fromfile(fh, "u1,3i4,4u1")
        assert (f["f0"] == 3).all()
        return v[f["f1"]]


def inside(tri, q):
    # Cast rays along +z. Query a circle enclosing each projected triangle,
    # then test its barycentric coordinates and count crossings modulo two.
    tree = cKDTree(q[:, :2])
    parity = np.zeros(len(q), np.uint8)
    for start in range(0, len(tri), 4096):
        t = tri[start : start + 4096]
        c = t[:, :, :2].mean(1)
        radius = np.linalg.norm(t[:, :, :2] - c[:, None], axis=-1).max(1)
        hit = tree.query_ball_point(c, radius)
        i = np.repeat(np.arange(len(t)), list(map(len, hit)))
        if not len(i):
            continue
        j = np.concatenate(hit).astype(int)
        a, b, d = t[i].transpose(1, 0, 2)
        u, v = b - a, d - a
        x, y, z = (q[j] - a).T
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = (x * v[:, 1] - y * v[:, 0]) / det
            s = (y * u[:, 0] - x * u[:, 1]) / det
            ok = (r >= 0) & (s >= 0) & (r + s <= 1) & (r * u[:, 2] + s * v[:, 2] > z)
        np.bitwise_xor.at(parity, j[ok], 1)
    return parity.astype(bool)


def sample(tri, rng):
    a, b, c = tri.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i = rng.choice(len(area), 30000, p=area / area.sum())
    u, v = rng.random((2, len(i), 1))
    return a[i] + np.sqrt(u) * ((1 - v) * (b[i] - a[i]) + v * (c[i] - a[i]))


# Same signed-power parametrization and arc-length grid as sqpipe/superquadric.py.
def sp(x, e):
    return np.sign(x) * np.abs(x) ** e


def angles(a, b, e, h, n):
    x = np.linspace(-h, h, 8192)
    d = np.hypot(a * np.diff(sp(np.cos(x), e)), b * np.diff(sp(np.sin(x), e)))
    cum = np.r_[0, d.cumsum()]
    return np.interp(np.linspace(0, cum[-1], n + 1), cum, x)


def triangles(params):
    size, R, t, eps = params
    a, b, c = size
    e, f = eps
    lat = angles(max(a, b), c, e, np.pi / 2, 32)[:, None]
    lon = angles(a, b, f, np.pi, 64)[None, :]
    co = sp(np.cos(lat), e)
    co[[0, -1]] = 0
    x, y, z = np.broadcast_arrays(
        a * co * sp(np.cos(lon), f), b * co * sp(np.sin(lon), f), c * sp(np.sin(lat), e)
    )
    p = np.stack([x, y, z], -1) @ R.T + t
    p[:, -1] = p[:, 0]
    return np.concatenate(
        [
            np.stack(l, 2).reshape(-1, 3, 3)
            for l in [
                (p[:-1, :-1], p[:-1, 1:], p[1:, 1:]),
                (p[:-1, :-1], p[1:, 1:], p[1:, :-1]),
            ]
        ]
    )


def score(parts, q, truth, ref):
    mask = np.zeros(len(q), bool)
    for size, R, t, (e, f) in parts:
        x, y, z = (np.abs((q - t) @ R) / size).T
        mask |= (x ** (2 / f) + y ** (2 / f)) ** (f / e) + z ** (2 / e) <= 1
    pred = sample(
        np.concatenate([triangles(p) for p in parts]), np.random.default_rng(1)
    )
    cd = sum(cKDTree(a).query(b)[0].mean() for a, b in [(ref, pred), (pred, ref)]) / 2
    return (mask & truth).sum() / (mask | truth).sum(), cd


def fit(d, seed):
    rng = None if seed is None else np.random.default_rng(seed)
    for i, x in enumerate(d["points"].astype(float)):
        size, t = fit_box(x, rng)
        scale = d["frame_scale"][i]
        R = d["frame_rotation"][i]
        shift = scale * (R @ t) + d["frame_center"][i]
        yield (
            size * scale / d["norm_scale"],
            R,
            shift / d["norm_scale"] + d["norm_center"],
            np.array([0.5, 0.5]),
        )


def main(root, output):
    output.mkdir(exist_ok=True, parents=True)
    rows = []
    for name in ["rod", "hand", "sofa", "dog", "pot"]:
        folder = root / (name + "_out" + ("_remeshing" if name == "sofa" else ""))
        data = np.load(folder / (name + "_part_samples.npz"))
        mesh = read_mesh(folder / (name + "_segmentation.ply"))
        src = json.loads((folder / (name + "_superquadrics.json")).read_text())
        neural = [
            tuple(
                np.array(p[k])
                for k in ["scale", "rotation_matrix", "translation", "eps"]
            )
            for p in src["superquadrics"]
        ]
        assert len(neural) == len(data["points"]) and all(
            p["depth"] == 0 for p in src["superquadrics"]
        )
        lo, hi = mesh.min((0, 1)), mesh.max((0, 1))
        pad = 0.05 * (hi - lo)
        q = np.random.default_rng(0).uniform(lo - pad, hi + pad, (100000, 3))
        truth = inside(mesh, q)
        ref = sample(mesh, np.random.default_rng(0))
        methods = {
            "neural": neural,
            "fixed_eps": [(a, R, t, np.array([0.5, 0.5])) for a, R, t, e in neural],
            "PCA": list(fit(data, None)),
        }
        for seed in [0, 1, 2]:
            methods["random" + str(seed)] = list(fit(data, seed))
        for k, parts in methods.items():
            iou, cd = score(parts, q, truth, ref)
            rows.append([name, k, len(parts), iou, cd])
            print(*rows[-1], flush=True)
            np.savez(
                output / (name + "_" + k + ".npz"),
                **dict(
                    zip(
                        ["scale", "rotation", "translation", "eps"],
                        map(np.stack, zip(*parts)),
                    )
                ),
            )
    with open(output / "scores.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["shape", "method", "parts", "iou", "chamfer"])
        w.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
