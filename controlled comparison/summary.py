"""Read stored experiment files from the project root. All averages weight shapes equally."""

import csv
from pathlib import Path
import json
import sys
import numpy as np

results = Path(sys.argv[1] if len(sys.argv) > 1 else "experiments/results")
runs = list(csv.DictReader(open(results / "scores.csv")))
shapes = ["rod", "hand", "sofa", "dog", "pot"]


def scores(name):
    groups = []
    for s in shapes:
        rows = [
            (float(r["iou"]), float(r["chamfer"]))
            for r in runs
            if r["shape"] == s and r["method"].startswith(name)
        ]
        assert len(rows) == (3 if name == "random" else 1)
        groups.append(np.mean(rows, axis=0))
    return np.array(groups)


def saved(is_baseline):
    values = []
    for s in shapes:
        folder = (
            s
            + ("_baseline" if is_baseline else "_out")
            + ("_remeshing" if s == "sofa" else "")
        )
        m = json.loads(
            (Path("out") / folder / (s + "_superquadrics.json")).read_text()
        )["metrics"]
        values.append([m["iou"], m["chamfer"]])
    return np.array(values)


for name, d in [("saved PCA", saved(True)), ("saved neural", saved(False))] + [
    (k, scores(k)) for k in ["PCA", "random", "fixed_eps", "neural"]
]:
    print(name, "mean IoU and CD", d.mean(0), "without pot", d[:-1].mean(0))
    for shape, pair in zip(shapes, d):
        print(" ", shape, *pair)
for base, fit in [(saved(True), saved(False)), (scores("random"), scores("neural"))]:
    print(
        "IoU difference (percentage points)",
        100 * (fit[:, 0].mean() - base[:, 0].mean()),
    )
    print("Mean CD reduction (%)", 100 * (1 - fit[:, 1].mean() / base[:, 1].mean()))
sofa = np.loadtxt(
    results / "common_sofa.csv", delimiter=",", skiprows=1, usecols=(2, 3, 4)
).reshape(10, 2, 3)
print("Original and remeshed, directional means then CD", sofa.mean(0))
print("CD sample SD", sofa[:, :, 2].std(0, ddof=1))
print("Trials with lower CD after remeshing", np.sum(sofa[:, 1, 2] < sofa[:, 0, 2]))
