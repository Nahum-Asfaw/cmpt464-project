"""Compare both saved neural sofa fits against the same original surface."""

from .compare import read_mesh, sample, triangles, Path, sys, json, np, cKDTree, csv

root, output = map(Path, sys.argv[1:])
orig = root / "sofa_out_no_remeshing" / "sofa_segmentation.ply"
orig_mesh = read_mesh(orig)
fits = {}
for run in ["sofa_out_no_remeshing", "sofa_out_remeshing"]:
    src = json.loads((root / run / "sofa_superquadrics.json").read_text())
    parts = [
        tuple(
            np.array(p[k]) for k in ["scale", "rotation_matrix", "translation", "eps"]
        )
        for p in src["superquadrics"]
    ]
    fits[run] = np.concatenate([triangles(p) for p in parts])
with open(output / "common_sofa.csv", "w", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["seed", "run", "ref_to_fit", "fit_to_ref", "chamfer"])
    for seed in range(10):
        ref = sample(orig_mesh, np.random.default_rng(2 * seed))
        for run, tri in fits.items():
            pred = sample(tri, np.random.default_rng(2 * seed + 1))
            d = [cKDTree(a).query(b)[0].mean() for a, b in [(pred, ref), (ref, pred)]]
            writer.writerow([seed, run, *d, np.mean(d)])
