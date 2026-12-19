# closed-form-gmr

A closed-form triangle-to-Gaussian conversion for the
[Gaussian Mesh Renderer (GMR)](https://github.com/huntorochi/Gaussian-Mesh-Renderer).
It is one file, `gmr_conversion.py`, and needs only PyTorch.

## The idea

GMR replaces every triangle with a flat 3D Gaussian. To get its covariance, GMR builds a local 2D frame in the
triangle's plane, computes the triangle's second moments there, eigendecomposes them, rescales the eigenvalues so that
the 1σ ellipse has the triangle's area, and lifts the result back to 3D.

All of that equals one formula. With the centroid $m = \tfrac13(v_1+v_2+v_3)$ and the face normal $n$:

$$
\Sigma = \frac{\kappa}{12}\sum_{h=1}^{3}(v_h - m)(v_h - m)^\top + s_z^2\, n n^\top .
$$

The first term is κ times the triangle's moment covariance. GMR's area rule always yields the same scale,
$\kappa_{\mathrm{GMR}} = 6\sqrt3/\pi \approx 3.308$, for every non-degenerate triangle. The second term gives the
kernel a small thickness $s_z$ along the normal.

Why this helps:

- **Exact gradients.** The formula is quadratic in the vertices. The gradient of an eigendecomposition contains
  $1/(\lambda_1-\lambda_2)$, which blows up on near-equilateral triangles; this one does not.
- **Less memory.** No eigensolver, so no ~256 KB of GPU workspace per face.
- **Faster.** No local frame and no eigendecomposition.
- **κ is a parameter.** κ = 1 is moment matching (the forward-KL-optimal Gaussian); κ_GMR reproduces GMR.

## Usage

```python
import torch
from gmr_conversion import closed_form, KAPPA_GMR

verts = torch.rand(100, 3, device="cuda", requires_grad=True)   # [V, 3]
faces = torch.randint(0, 100, (200, 3), device="cuda")          # [F, 3]
colors = torch.rand(100, 3, device="cuda")                      # [V, 3], per vertex (optional)

means, covars, face_colors, valid = closed_form(verts, faces, colors, kappa=KAPPA_GMR)
# means [F, 3], covars [F, 3, 3], face_colors [F, 3], valid [F] (bool)
```

The output plugs straight into gsplat's rasterizer with full covariances:

```python
from gsplat import rasterization

img, alpha, _ = rasterization(means=means, quats=None, scales=None, covars=covars,
                              opacities=torch.ones(len(means), device="cuda"), colors=face_colors,
                              viewmats=viewmats, Ks=Ks, width=W, height=H)
```

## API

| Name | What it is |
|---|---|
| `closed_form(verts, faces, vert_colors=None, kappa=KAPPA_GMR, short_z=1e-3, eps=1e-14, normals=None)` | The closed-form conversion. Returns `(means, covars, colors, valid)`. `colors` is the mean of the three vertex colours, or `None`. `valid` is always all `True`. Pass `short_z=0` to drop the thickness term. Pass `normals` ([F, 3]) to reuse face normals you already have. |
| `gmr_original(verts, faces, vert_colors=None, kappa=None, short_z=1e-3, eps=1e-14, normals=None)` | A line-by-line port of GMR's `mesh_facets_to_3d_covars`, for comparison. `kappa=None` reproduces GMR exactly. A number rescales the result to that κ. `valid` marks faces with non-zero area. |
| `closed_form_factor(verts, faces, kappa=KAPPA_GMR)` | A square-root factor $L$ ([F, 3, 3], rank 2) with $LL^\top$ equal to the in-plane covariance. Useful for kernels that take a factor instead of the full matrix. |
| `face_normals(verts, faces)` | Unit face normals, [F, 3]. |
| `KAPPA_GMR` | $6\sqrt3/\pi \approx 3.308$, the scale GMR uses. |
| `KAPPA_KL` | 1.0, moment matching. |
| `excess_kl(kappa)` | Extra KL divergence (in nats) of scale κ over the optimum: $\log\kappa + 1/\kappa - 1$. |
| `C2_MIN_KL` | The minimum KL divergence between a uniform triangle and a planar Gaussian, $\log\frac{\pi e}{3\sqrt3} \approx 0.497$ nats. The same for every triangle. |

## Using it in GMR

Replace the body of GMR's `mesh_facets_to_3d_covars` with a call to `closed_form`. `experiments/gmr_runner.py` does this
without editing GMR: it subclasses GMR's scene class and switches between the two conversions with `--conversion`.

## Accuracy

With κ = κ_GMR, `closed_form` matches GMR's own `main.py` up to round-off. The only difference is that GMR takes the
face normals from pytorch3d, which computes them in float32 even for float64 vertices. `experiments/exp_conversion.py`
(part `e`) checks this.
