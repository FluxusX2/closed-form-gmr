# Experiments

These scripts produce every number, table and figure in the paper. Run them from the repository root; they write to
`results/`. For installation, see the [main README](../README.md).

All scripts import the conversion from [`closed-form-gmr/gmr_conversion.py`](../closed-form-gmr/). The training scripts
also import GMR's released `main.py` from the `Gaussian-Mesh-Renderer/` submodule, unchanged.

## Overview

```
closed-form-gmr/gmr_conversion.py
        │
        ├──► gmr_runner.py ◄── sweep.py ──► results/runs/*, results/sweep_table.json ──► make_figures.py table ──► Table II
        │         ├─ baseline: --conversion gmr ──► results/runs/baseline_gmr_original_ico6_s0/
        │         └─ results/runs/*/mesh_final.ply + ground-truth/*.glb ──► make_comparison.py ──► comparison figure
        │
        ├──► exp_conversion.py ──► results/conversion/conversion_ersi.json ──► Table I (copied by hand)
        │
        └──► exp_footprint.py ──► results/footprint/footprint_ab.json ──► make_figures.py ──► Fig. 1
```

| Script | What it does | Output | Paper |
|---|---|---|---|
| `gmr_runner.py` | One full GMR training run, then evaluation | `results/runs/<tag>/` | Baseline, Table II |
| `sweep.py` | Many `gmr_runner.py` runs over κ, image resolution, mesh level and seed | `results/runs/`, `results/sweep_table.json` | Table II |
| `exp_conversion.py` | Compares the released and the closed-form conversion | `results/conversion/` | Sec. 2, Table I |
| `exp_footprint.py` | Which κ gives the best coverage of a flat patch | `results/footprint/` | Sec. 3, Fig. 1 |
| `make_figures.py` | Draws Fig. 1 and prints the LaTeX rows of Table II | `ExtendedAbstract/img/` | Fig. 1, Table II |
| `make_comparison.py` | Renders the ground truth next to the released GMR and the closed form at several κ | `ExtendedAbstract/img/` | Comparison figure |

## gmr_runner.py

Runs GMR's training exactly as released, with the same data loading, losses, optimizers and schedule (10,400 iterations
of 10 views; silhouette loss for the first 300 of 400 epochs, then RGB). It imports these from `main.py` and changes
only the conversion. `main.py` hard-codes a CUDA 12.5 path; the runner undoes this after the import.

After training, it evaluates the mesh:

- **Chamfer distance** and **normal consistency** against the ground-truth mesh, with 200k surface samples each. The
  ground-truth mesh is glTF (Y up); it is turned into GMR's coordinates with (x, y, z) → (x, −z, y).
- **PSNR**, **SSIM** (every 4th view) and **silhouette IoU** on the training views.

```bash
python experiments/gmr_runner.py --conversion closed --kappa 1.5           # closed form, κ = 1.5
python experiments/gmr_runner.py --conversion gmr --tag baseline_gmr_original_ico6_s0   # released GMR
```

| Option | Default | Meaning |
|---|---|---|
| `--conversion` | `closed` | `gmr` (released eigendecomposition) or `closed` |
| `--kappa` | none | Kernel scale. If not given, κ_GMR ≈ 3.31 (GMR's area rule) |
| `--ico_level` | 6 | Subdivision level of the initial icosphere (6 = 82k faces, as released; 5 = 4× fewer faces) |
| `--resize_ratio` | 1.0 | Image scale (0.5 = half resolution) |
| `--opacity` | 1.0 | Opacity of every kernel |
| `--short_z` | 1e-3 | Thickness $s_z$ along the normal |
| `--seed` | 0 | Random seed |
| `--sil_loss` | `mse` | Silhouette loss, `mse` (as released) or `bce` |
| `--object` | `other_e572_Black` | Object folder in `Gaussian-Mesh-Renderer/github_cache/Objaverse/` |
| `--tag` | derived from the options | Name of the output folder |
| `--out` | `results/runs` | Where the output folder goes |

Output in `results/runs/<tag>/`:

- `result.json`: config, metrics, training time, ms per iteration, peak GPU memory
- `log.txt`: training log
- `loss_curve.npy`: RGB loss per epoch
- `mesh_final.ply`: the reconstructed mesh

## sweep.py

Calls `gmr_runner.py` (with the closed form) once per configuration, one after the other. Runs whose `result.json`
already exists are skipped, so an interrupted sweep can be restarted.

```bash
python experiments/sweep.py --plan main,res,ico5,ico5x,seeds   # all 25 runs of the paper, ~5 min each
python experiments/sweep.py --collect                         # print a table, write results/sweep_table.json
```

| Plan | κ values | Setting | Pixels per face |
|---|---|---|---|
| `main` | 0.5, 1, 1.5, 2, 2.5, κ_GMR, 5 | released: ico 6, full resolution | 2.7 px² |
| `res` | 0.5, 1, 1.5, 2, κ_GMR, 5 | half image resolution | 0.7 px² |
| `ico5` | 1, 1.5, 2, 2.5, κ_GMR, 5 | coarser mesh (ico 5) | 10.8 px² |
| `ico5x` | 8, 12 | coarser mesh; extends `ico5`, whose optimum was at the edge | 10.8 px² |
| `seeds` | 1.5, κ_GMR | released setting, seeds 1 and 2 | 2.7 px² |

The released-GMR baseline is not part of any plan; run it with `gmr_runner.py --conversion gmr` (see above).

## exp_conversion.py

Compares GMR's eigendecomposition conversion with the closed form, in four parts. Pass the letters of the parts to run
(default `ersi`, all four). The results are saved after each part.

```bash
python experiments/exp_conversion.py ersi
```

| Part | Name | What it measures | Paper |
|---|---|---|---|
| `e` | exactness | Closed form vs. GMR's own `main.py` method, in float64, on a regular and a jittered icosphere | Sec. 2 |
| `r` | robustness | Per-face gradient error in float32 and float64 against a float64 reference, and how it depends on the eigenvalue gap | Sec. 2, Table I (gradient error) |
| `s` | speed | Time and memory of the conversion alone (forward + backward), from 20k to 1.3M faces | Table I (conversion, extra memory) |
| `i` | iteration | One full GMR training step with each conversion, plus the cost of each regulariser | Table I (training iteration, peak memory) |

The speed part also tries `torch.compile`, which is skipped where Triton is not available (Windows).
Out-of-memory cases are recorded as `null` and appear as "OOM" in Table I.

Output: `results/conversion/conversion_<parts>.json`.

## exp_footprint.py

Finds the κ that makes the rendered kernels cover a triangle patch best.

```bash
python experiments/exp_footprint.py --part ab
```

- **Part `a`, plane analysis.** Patches of 1 to 4096 faces in the plane, without pixels. It computes the coverage of
  the composited kernels exactly (up to quadrature) and finds the κ with the lowest error against the patch's
  indicator. It also searches opacity and κ jointly. Paper, Sec. 3: the optimum grows from 1.8 (1 face) to 2.5 (64)
  and 3.5 (4096).
- **Part `b`, rendering with gsplat.** A flat 144-face patch with random face colours, rendered with gsplat at face
  edges of 1 to 16 pixels and compared with a supersampled hard rasterisation (4 to 32 samples per pixel axis). This includes gsplat's 0.3 px²
  prefilter. Paper, Fig. 1.

Part `a` runs on the CPU if there is no GPU. Part `b` needs gsplat and a GPU.

Output: `results/footprint/footprint_<part>.json`.

## make_figures.py

```bash
python experiments/make_figures.py          # Fig. 1 from results/footprint/footprint_ab.json
python experiments/make_figures.py table    # LaTeX rows of Table II from results/runs/sweep_closed_*/result.json
```

The figure is written to `ExtendedAbstract/img/fig_footprint.pdf` (and a PNG preview). The table rows, and the
Chamfer distances of the seed runs, are printed to the terminal.

## make_comparison.py

Draws the qualitative comparison: the ground truth next to the released GMR and the closed form at κ_GMR, 1.5 and 0.5
(all ico 6, full resolution). Row 1 shows each mesh shaded from the same camera, row 2 a close-up, and row 3 each
reconstruction coloured by its vertices' distance to the ground-truth surface, on a shared colour scale.

```bash
python experiments/make_comparison.py
python experiments/make_comparison.py --view 35,20 --zoom 0.58,0.70,0.98,0.99 --gt path/to/model.glb
```

It reads the saved meshes in `results/runs/*/mesh_final.ply` and the ground-truth `.glb`. Put that file in
`experiments/ground-truth/` (the default for `--gt`), or pass its path. It is the processed Objaverse model from GMR's
data download (`Gaussian-Mesh-Renderer/github_cache/Objaverse/other_e572_Black/processed_models/*.glb`). It is not in
this repository: it is 173 MB and under the Objaverse license.

The renderer is a small z-buffer rasteriser in numpy, so the script needs no GPU, gsplat or pytorch3d, only numpy,
scipy, trimesh and matplotlib.

| Option | Default | Meaning |
|---|---|---|
| `--gt` | `experiments/ground-truth/` | Ground-truth `.glb`, or a folder containing it |
| `--view` | `35,20` | Camera azimuth and elevation in degrees |
| `--zoom` | `0.58,0.70,0.98,0.99` | Close-up region (x0,y0,x1,y1 as fractions of the panel); `none` drops the close-up row |
| `--res` | 1200 | Render size in pixels (longest side, before cropping) |
| `--vmax` | 95th percentile | Top of the distance colour scale |
| `--width` | 7.16 | Figure width in inches (7.16 = two IEEE columns) |
| `--name` | `fig_comparison` | Output file name |

The figure is written to `ExtendedAbstract/img/<name>.pdf` and `.png`.

## Windows

Run every script that uses gsplat inside the MSVC x64 environment:

```
cmd /c "experiments\vsrun.cmd python experiments\<script>.py <args>"
```

`vsrun.cmd` loads Visual Studio 2022's `vcvars64.bat` and sets `NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor`, which
the CUDA 13 headers need. Edit the Visual Studio path and `TORCH_CUDA_ARCH_LIST` (8.9 = RTX 40 series) for your machine.
See the main README for the gsplat patch.
