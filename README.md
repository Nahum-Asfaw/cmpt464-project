# sqpipe: Mesh → Learned Convex Decomposition → Neural Fitting of Superquadrics

* **Segmentation:** *Learning Convex Decomposition via Feature Fields* (Yang, Huang, Uy, Sharp; NVIDIA, CVPR 2026),
  [nv-tlabs/learning-convex-decomposition](https://github.com/nv-tlabs/learning-convex-decomposition).
  It is imported from a local clone, not copied into this package.

## Install

The LCD network is **CUDA-only**. Set up its environment first; LCD uses Python 3.10, PyTorch 2.4 and CUDA 12.4.
```
conda create -n convex_decomposition python=3.10
conda activate convex_decomposition
conda install -y nvidia/label/cuda-12.4.0::cuda 
pip install psutil
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install lightning==2.2 h5py yacs trimesh scikit-image loguru pytz scikit-learn
pip install Werkzeug==2.2.2  pymeshlab  libigl==2.6.1 embreex einops  rtree pyfqmr  matplotlib boto3 numba pymeshlab==2023.12.post3
pip install mesh2sdf tetgen vtk
conda install -y -c conda-forge cmake=3.27 ninja pybind11 compilers
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
```

Then run

```bash
pip install huggingface_hub
bash scripts/setup_lcd.sh            # clones LCD to third_party/ and downloads model_convexdecomp.ckpt
conda env create -f third_party/learning-convex-decomposition/environment.yml
conda activate convex_decomposition
pip install -e .                     # numpy, scipy, trimesh (already in the LCD env)
export LCD_ROOT=$PWD/third_party/learning-convex-decomposition
```

The network net.pt is included in this repo, and can be built yourself on https://colab.research.google.com/github/Nahum-Asfaw/cmpt464-project/blob/fitter/notebooks/neural_fitter_colab.ipynb#scrollTo=tDznhCuSMNJk

The network trains on 60 objaverse meshes, with `train_fitter` in `sqpipe`.
A warning: The colab implementation needs access to your google drive to output its files.
If you are not interested, it can also be run locally by setting ``USE_DRIVE = FALSE`` in ``notebooks\neural_fitter_colab.ipynb``.
On colab, the networks takes ~1 hour to run. It has not been tested locally.

## Run

```bash
python -m sqpipe run mesh.obj --out output_dir/ --lcd-root third_party/* --fitter sqpipe/neural_fitter.py:MyNetFitter --fitter-kwargs '{"weights": "net.pt"}'
```
As a baseline, the pipline can be run without the fitter, approximating the superquadrics with
rounded boxes:
```bash
python -m sqpipe run mesh.obj --out output_dir/ --lcd-root third_party/* 
```


Main options:
* `--eps`: LCD concavity threshold. Lower gives more parts; LCD's default is 0.10.
* `--max-parts`: hard cap on the number of parts.
* `--watertight`: run LCD's remesh first. LCD works best on watertight, manifold meshes.
* `--point-mode surface+cap|surface|hull`: which points go into each part sample.
* `--split-chamfer`, `--split-max-depth`, `--split-min-gain`: control split refinement.

NOTE: for `--watertight`, in ``third_party/learning-convex-decomposition/preprocess_input.py``, ``nobisect= 1.0`` create a type error. set it to ``nobisect=1``

`--watertight` also needs pyvista to be installed. run
``python -m pip install pyvista``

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
