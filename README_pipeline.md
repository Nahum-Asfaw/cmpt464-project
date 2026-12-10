# sqpipe: mesh → learned convex decomposition → your superquadric fitter

```
mesh ─► [1] LCD segmentation ─► [2] part samples ─► [3] YOUR fitter ─► [4] split-only refinement ─► superquadrics
        (NVIDIA feature field +    (fixed N points,      (PrimitiveFitter      (bisect badly fitted parts
         concavity-driven splits)   normals, cap flags,    .fit_batch)           with LCD's own split;
                                    canonical frame)                             never merges)
```

* **Segmentation:** *Learning Convex Decomposition via Feature Fields* (Yang, Huang, Uy, Sharp; NVIDIA, CVPR 2026),
  [nv-tlabs/learning-convex-decomposition](https://github.com/nv-tlabs/learning-convex-decomposition).
  It is imported from a local clone, not copied into this package.
* **Fitting:** you supply it. Subclass `PrimitiveFitter`. Stages 1–2 can also run on their own, to build training or inference inputs for your network.
* **No merging:** parts only ever get split.

## Install

The LCD network is **CUDA-only**. Set up its environment first; LCD uses Python 3.10, PyTorch 2.4 and CUDA 12.4.

```bash
pip install huggingface_hub
bash scripts/setup_lcd.sh            # clones LCD to third_party/ and downloads model_convexdecomp.ckpt
conda env create -f third_party/learning-convex-decomposition/environment.yml
conda activate convex_decomposition
pip install -e .                     # numpy, scipy, trimesh (already in the LCD env)
export LCD_ROOT=$PWD/third_party/learning-convex-decomposition
```

## Run

```bash
# stages 1-2 only: segment + write the fitter inputs
python -m sqpipe segment mesh.obj --out out/ --n-points 1024 --frame pca

# stages 1-4 with your fitter (module path or file path)
python -m sqpipe run mesh.obj --out out/ \
    --fitter my_pkg.fitters:MyNetFitter --fitter-kwargs '{"weights": "net.pt"}' --split-refine

# no GPU? test the plumbing with geometric stand-in features (NOT the LCD network)
python -m sqpipe run examples/table.obj --out out/ --debug-segmenter --eps 0.3
```

Main options:
* `--eps`: LCD concavity threshold. Lower gives more parts; LCD's default is 0.10.
* `--max-parts`: hard cap on the number of parts.
* `--watertight`: run LCD's remesh first. LCD works best on watertight, manifold meshes.
* `--point-mode surface+cap|surface|hull`: which points go into each part sample.
* `--split-chamfer`, `--split-max-depth`, `--split-min-gain`: control split refinement.

Outputs, all in the input mesh's original coordinates:

| file | content |
|---|---|
| `<name>_segmentation.ply` | Input mesh after LCD preprocessing, with faces colored by LCD part. Gray faces are skipped parts. |
| `<name>_part_samples.npz` | Stage-2 tensors (see below). |
| `<name>_part_samples.ply` | The same samples as a point cloud. Cap points are drawn lighter. |
| `<name>_segmentation.json` | Per-part stats, normalization and every parameter used. |
| `<name>_superquadrics.json` | `run` only. One record per primitive: `eps`, `scale`, `rotation_matrix`, `quaternion_xyzw`, `translation`, `volume`. Also per-part Chamfer, global metrics (Chamfer, IoU) and parameters. |
| `<name>_superquadrics.ply` / `.glb` | `run` only. Primitive meshes, one color each. |
| `<name>_final_segmentation.ply`, `_fitted_points.ply` | `run` only. Face sets and samples after splits, colored like the primitives. |

## Plugging in your fitter

```python
from sqpipe import PrimitiveFitter, Superquadric, stack_samples

class MyNetFitter(PrimitiveFitter):
    frame = "pca"              # "pca" | "centered" | "mesh"
    n_points = 1024            # fixed, so samples stack into a batch
    point_mode = "surface+cap" # "surface+cap" | "surface" | "hull"

    def fit_batch(self, samples):                 # list[PartSample]
        pts, nrm, cap = stack_samples(samples)    # (P,N,3) f32, (P,N,3) f32, (P,N) bool
        ...                                       # run your network
        return [Superquadric(eps=e, scale=a, rotation=R, translation=t) for ...]
```

Rules:
* Return one `Superquadric`, or `None` to skip the part, per sample.
* Express each result **in that sample's frame**. The pipeline maps it back to the input coordinates.
* You can override `fit(sample)` instead of `fit_batch`.
* Split refinement calls `fit_batch` once per level, so batching still applies.

`examples/neural_fitter_template.py` is a runnable PyTorch skeleton. It shows valid output heads:
* `eps` through a sigmoid into [0.1, 1.9]
* `scale` through softplus
* rotation as a 6D representation followed by Gram–Schmidt

### What a `PartSample` contains
| field | |
|---|---|
| `points`, `normals` | `(N,3)` in the sample's canonical frame. Normals are unit length and point outward. |
| `is_cap` | `(N,)` True for points on the part's convex hull that cover the cut interface. See below. |
| `frame` | `CanonicalFrame(center, scale, rotation)`: `p_fit = Rᵀ(p_mesh − center)/scale`. Also has `sq_from_frame` / `sq_to_frame`. |
| `face_indices`, `area`, `diag`, `concavity`, `depth`, `parent` | Bookkeeping. `depth > 0` marks a part produced by split refinement. |

Frames:
* `mesh`: LCD's normalized frame, with the whole mesh in [−0.9, 0.9]³.
* `centered`: part bounding-box center at the origin, scaled into the unit ball.
* `pca`: `centered`, then rotated so x/y/z follow the part's principal axes from largest to smallest variance. The frame is right-handed, and axis signs are fixed by skewness, so it is deterministic.

**Why caps?** A part cut from a closed mesh is an open surface: the interface where it met its neighbors has no faces. A primitive fitted only to that open surface drifts through the missing side. LCD parts are near-convex, so hull points far from the part's own surface stand in for the interface. By default they are at most 50% of the sample, allocated by area. Use `--point-mode surface` if your network should see only real surface points. The `is_cap` flag also lets you down-weight caps in a loss.

### Superquadric convention
`F(x) = (|x/a1|^(2/e2) + |y/a2|^(2/e2))^(e2/e1) + |z/a3|^(2/e1)`, with `[x,y,z] = Rᵀ(p − t)`.
* F < 1 means inside.
* The columns of `R` are the local axes.
* eps ∈ (0, 2] keeps the shape convex.

## Python API

```python
from sqpipe import ConvexDecompSegmenter, SegmentationParams, PipelineParams, load_mesh, run_pipeline
from sqpipe.export import save_result, save_part_samples

seg = ConvexDecompSegmenter("ckpt/model_convexdecomp.ckpt", repo_root=LCD_ROOT,
                            params=SegmentationParams(eps=0.1, max_parts=50))
res = run_pipeline(load_mesh("mesh.obj"), seg, fitter=None)        # stages 1-2 only
save_part_samples(res.samples, "parts.npz", res.segmentation)      # batch them later

res = run_pipeline(load_mesh("mesh.obj"), seg, MyNetFitter(), PipelineParams(split_refine=True))
save_result(res, "out/", stem="mesh")
```

`res.segmentation.split(face_indices)` exposes LCD's feature-space bisection if you want to drive refinement yourself.

## How the stages work

1. **Segmentation (`segmentation.py`).** This follows LCD's own inference path, calling the repository's functions:
   * Mesh preparation, as in `InferenceData.__getitem__`: normalize to [−0.9, 0.9]³, clean with pymeshlab, convert quads to triangles, refine large faces, sample a 100k-point cloud, and build the patch graph.
   * Features, as in `Model.predict_step`: PVCNN → triplane transformer → per-face features, L2-normalized, under fp16 autocast like Lightning's `16-mixed` mode.
   * Decomposition: `convex_decomposition` runs recursive ward bisection on the patch graph in feature space. A part stops splitting when its concavity ≤ `eps` or the part count reaches `max_parts`.

   Two upstream functions crash on degenerate pieces, so both are wrapped:
   * `split_k2_features` fails on nodes made of a single patch.
   * `concavity` raises a QhullError on halves with fewer than 4 vertices or with coplanar vertices.

   The wrappers turn both cases into leaves. Such pieces are later skipped as too small.
2. **Part samples (`part_samples.py`).** Each part gets exactly N points, normals and cap flags, expressed in the canonical frame. Parts below `min_part_faces` faces or `min_part_area_frac` of the total area are skipped.
3. **Fitting (`pipeline.fit_parts`).**
   * Calls your `fit_batch` once.
   * Maps the results to the mesh frame, then to the original frame.
   * Scores each part by two-way Chamfer distance between its sample and the primitive's surface, reported in absolute and diagonal-relative terms.
   * Results that are `None` or non-finite are skipped and recorded.
4. **Split-only refinement (`pipeline.split_refine`).** Applies when `chamfer / part diagonal > split_chamfer_rel`.
   * The part is bisected with LCD's split and both halves are refit.
   * The split is kept only if the area-weighted Chamfer drops by at least `split_min_gain`.
   * This repeats up to `split_max_depth` levels below the LCD part.
   * Parts are never merged.

Even a perfect fit scores a Chamfer of about 1% of the part diagonal, because of sampling noise. Keep `split_chamfer_rel` well above that.

## Tests

```bash
LCD_ROOT=... pytest -q tests
```

The tests cover:
* frame round trips
* cap placement and normal orientation
* mapping an oracle fit exactly back to the original frame
* the PCA baseline recovering a box
* fitter loading
* the "no merge" invariant and npz round trip, end to end with the CPU debug segmenter

The learned LCD feature path (`ConvexDecompSegmenter`) needs a CUDA GPU and is not covered by the CPU tests.

`PCABaselineFitter` is a **placeholder**: a rounded box spanning each part's robust extent along its principal axes. It exists for plumbing and as a lower bound to beat.
