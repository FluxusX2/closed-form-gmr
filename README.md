# Flat Gaussian Kernels as a Differentiable Forward Model for Meshes: Closed-Form Conversion and Kernel Scale

Code and data for the extended abstract by Maël Brodkorb and Ali Darijani (KIT).

The [Gaussian Mesh Renderer (GMR)](https://github.com/huntorochi/Gaussian-Mesh-Renderer) turns every mesh triangle
into a flat Gaussian and renders the result with [gsplat](https://github.com/nerfstudio-project/gsplat). GMR computes
each Gaussian with a local frame, an eigendecomposition and an area rule. We show that this equals a closed form:

$$
\Sigma = \frac{\kappa}{12}\sum_{h=1}^{3}(v_h - m)(v_h - m)^\top + s_z^2\, n n^\top,
\qquad \kappa_{\mathrm{GMR}} = \frac{6\sqrt3}{\pi} \approx 3.31 .
$$

The closed form needs no eigendecomposition. It gives exact gradients on near-equilateral faces, needs no 21 GB
eigensolver workspace, and makes GMR train 1.5× faster. It also turns the kernel scale κ into an explicit parameter.
We study which κ is best and show that the answer depends on how many pixels each face covers.

## Contents

```
closed-form-gmr/      The conversion itself (one file, needs only PyTorch). Reusable on its own.
experiments/          Scripts that produce every number, table and figure in the paper.
results/              Raw outputs of our runs (JSON, logs, loss curves, final meshes).
ExtendedAbstract/     LaTeX source of the paper; generated figures in ExtendedAbstract/img/.
Gaussian-Mesh-Renderer/   The released GMR code (git submodule, unmodified).
```

See [closed-form-gmr/README.md](closed-form-gmr/README.md) for how to use the conversion, and
[experiments/README.md](experiments/README.md) for what each script does.

## Main results

Object: the Objaverse object that comes with GMR (253 views at 512², ground-truth mesh). GPU: RTX 4070 Ti SUPER, 16 GB.

| | released GMR (eigh) | closed form |
|---|---|---|
| conversion, 82k faces, forward + backward | 18.4 ms | 3.7 ms |
| extra memory, 82k faces | 21.0 GB | 0.02 GB |
| max. gradient error (float32) | 9.9·10⁻² | 2.2·10⁻⁵ |
| full training run | 388 s | 258 s |
| Chamfer distance (×10⁻⁴), κ = κ_GMR | 8.58 | 8.50 |
| Chamfer distance (×10⁻⁴), κ = 1.5, 3 seeds | – | 8.38 ± 0.04 |

## Setup

We used Windows 11, Python 3.12, PyTorch 2.15 with CUDA 13.2, gsplat 1.5.3 and pytorch3d 0.7.9.
Linux should work as well and needs none of the Windows steps below.

1. **Clone with the GMR submodule.** The experiments import GMR's `main.py` unchanged, at commit `f609609`.

   ```bash
   git clone --recursive <this repository>
   # or, in an existing clone:
   git submodule update --init
   ```

   **Download the data.** The Objaverse object is not in the GMR repository. Download it from the Google Drive link
   in [GMR's README](https://github.com/huntorochi/Gaussian-Mesh-Renderer) and unzip it so that this folder exists:
   `Gaussian-Mesh-Renderer/github_cache/Objaverse/other_e572_Black/`. For the comparison figure, also copy the
   ground-truth model `other_e572_Black/processed_models/*.glb` into `experiments/ground-truth/`.

2. **Install the Python packages.** First install PyTorch with CUDA for your system (see pytorch.org), then:

   ```bash
   pip install gsplat==1.5.3 numpy scipy scikit-image trimesh matplotlib
   ```

   GMR's `main.py` has a few requirements of its own (for example `lpips` and `opencv-python`); see the submodule.

3. **Install pytorch3d 0.7.9.** GMR uses it only for mesh structures, normals and the regularisers, so a CPU-only
   build is enough:

   ```bash
   PYTORCH3D_FORCE_NO_CUDA=1 pip install --no-build-isolation \
     "git+https://github.com/facebookresearch/pytorch3d.git@590f1630a5c83e053d7f34af2b2c0b4cb3794282"
   ```

   Always `import torch` before `pytorch3d`.

4. **Check that gsplat works.** gsplat compiles its CUDA extension on the first call. This takes about 2 minutes and is
   cached afterwards.

### Windows only

- Run every script that renders inside the MSVC x64 environment, with `NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor`
  (the CUDA 13 headers need the conforming MSVC preprocessor). `experiments/vsrun.cmd` does both:

  ```
  cmd /c "experiments\vsrun.cmd python experiments\<script>.py <args>"
  ```

- In gsplat's `gsplat/cuda/_backend.py`, replace the GCC flag `-Wno-attributes` with `extra_cflags = ["/O2"]` on Windows.
- `torch.compile` does not work on Windows (no Triton). The one benchmark that uses it is skipped.

### GPU memory

The **released** conversion allocates about 256 KB of eigensolver workspace per face, so a GMR baseline run peaks at
about 22 GB. On our 16 GB card the Windows driver paged this to host memory. On Linux the driver does not do this, so
the baseline and the GMR column of Table I will likely run out of memory on a GPU with less than 24 GB. A training run
with the closed form peaks at 1.3 GB.

## Reproducing the paper

Run all commands from the repository root. Each one writes to `results/`. The results of our runs are already there,
so you can also skip straight to the last three steps (figures and table).

| Paper | Command |
|---|---|
| Table I, Sec. 2 | `python experiments/exp_conversion.py ersi` |
| Sec. 3 (plane analysis), Fig. 1 | `python experiments/exp_footprint.py --part ab` |
| Baseline (released GMR) | `python experiments/gmr_runner.py --conversion gmr --tag baseline_gmr_original_ico6_s0` |
| Table II, seed comparison | `python experiments/sweep.py --plan main,res,ico5,ico5x,seeds` |
| | `python experiments/sweep.py --collect` |
| Fig. 1 | `python experiments/make_figures.py` |
| Table II (LaTeX rows) | `python experiments/make_figures.py table` |
| Comparison figure | `python experiments/make_comparison.py` |

The baseline trains in 388 s. The sweep has 25 runs of about 5 minutes each.
The numbers in Table I were copied from `results/conversion/conversion_ersi.json` by hand.

## Citation

```bibtex
@inproceedings{brodkorb_flat_2027,
  title     = {Flat Gaussian Kernels as a Differentiable Forward Model for Meshes: Closed-Form Conversion and Kernel Scale},
  author    = {Brodkorb, Ma{\"e}l and Darijani, Ali},
  booktitle = {ISCS 2027},
  year      = {2027}
}
```

Please also cite GMR:

```bibtex
@inproceedings{liu_gaussian_2026,
  title     = {Gaussian Mesh Renderer for Lightweight Differentiable Rendering},
  author    = {Liu, Xinpeng and Okura, Fumio},
  booktitle = {ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2026},
  doi       = {10.1109/ICASSP55912.2026.11462100}
}
```

## License

The code is released under the MIT License; see [LICENSE](LICENSE). `gmr_original` in
`closed-form-gmr/gmr_conversion.py` is ported from GMR, which is also MIT-licensed; its notice is included in
[LICENSE](LICENSE). The Objaverse data are not part of this repository and are under their own license.
