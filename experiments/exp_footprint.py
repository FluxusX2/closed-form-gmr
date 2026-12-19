"""RQ1: which covariance scale kappa does a footprint (coverage) criterion select?

(a) Plane analysis in simplex coordinates (exact up to quadrature):
    alpha(y) = min(0.999, o exp(-d^2/2)),  d^2 = (y-mu)^T (kappa S)^-1 (y-mu), zero below 1/255 (gsplat).
    - single triangle:   L(kappa) = int l(alpha, 1_Delta) / area(Delta)
    - patch of n^2 faces (midpoint subdivision = affine image of the equilateral tiling):
      C = 1 - prod_j (1 - alpha_j)   (accumulated alpha of coplanar splats; order independent)
      Every face has the same stencil, so log T = conv(lattice impulses, log(1 - alpha_stencil)).
(b) Rendering check with gsplat: an equilateral patch of n^2 faces with random face colours,
    viewed head-on, against a 16x16-supersampled hard rasterisation, for several face sizes
    in pixels (captures eps2d = 0.3 px^2 dilation, the alpha clamp and pixel sampling).
"""
import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "results", "footprint")
KAPPA_GMR = 6 * math.sqrt(3) / math.pi
AMAX, ATH = 0.999, 1.0 / 255.0
S_DELTA = np.array([[2.0, -1.0], [-1.0, 2.0]]) / 36.0
KAPPAS = np.round(np.concatenate([np.arange(0.15, 0.5, 0.05), np.arange(0.5, 2.0, 0.1), np.arange(2.0, 6.0, 0.25), np.arange(6.0, 16.01, 1.0)]), 4)


def alpha_of_d2(d2, o=1.0):
    a = o * torch.exp(-0.5 * d2)
    return torch.where(a >= ATH, a.clamp(max=AMAX), torch.zeros_like(a))


def losses(C, target, cell, area):
    eps = 1e-6
    Cc = C.clamp(eps, 1 - eps)
    mse = ((C - target) ** 2).sum() * cell / area
    bce = (-(target * torch.log(Cc) + (1 - target) * torch.log(1 - Cc))).sum() * cell / area
    l1 = (C - target).abs().sum() * cell / area
    holes = ((1 - C) * target).sum() * cell / area           # missing coverage inside
    leak = (C * (1 - target)).sum() * cell / area            # coverage outside
    return dict(mse=float(mse), bce=float(bce), l1=float(l1), holes=float(holes), leak=float(leak))


def plane_patch(n, kappa, o=1.0, m=24, dev="cpu"):
    """Patch of n^2 sub-triangles of the standard simplex. m grid samples per sub-triangle leg (m % 3 == 0)."""
    h = 1.0 / (n * m)
    Sk = kappa * S_DELTA / n ** 2
    Si = torch.tensor(np.linalg.inv(Sk), dtype=torch.float64, device=dev)
    rad = 3.4 * math.sqrt(np.linalg.eigvalsh(Sk).max())          # stencil radius (beyond the 1/255 cut-off)
    r = int(math.ceil(rad / h))
    off = torch.arange(-r, r + 1, device=dev, dtype=torch.float64) * h
    oy, ox = torch.meshgrid(off, off, indexing="ij")
    P = torch.stack([ox, oy], -1)
    d2 = torch.einsum("...i,ij,...j->...", P, Si, P)
    logk = torch.log1p(-alpha_of_d2(d2, o))                      # log(1 - alpha) stencil
    pad = r + 2
    N = n * m + 1 + 2 * pad
    imp = torch.zeros(N, N, dtype=torch.float64, device=dev)
    i = torch.arange(n, device=dev)
    I, J = torch.meshgrid(i, i, indexing="ij")
    up = I + J <= n - 1
    dn = I + J <= n - 2
    c1 = m // 3
    imp[pad + (J[up] * m + c1), pad + (I[up] * m + c1)] += 1     # up centroids ((i+1/3)/n, (j+1/3)/n)
    imp[pad + (J[dn] * m + 2 * c1), pad + (I[dn] * m + 2 * c1)] += 1  # down centroids ((i+2/3)/n, (j+2/3)/n)
    L = N + 2 * r  # linear convolution via FFT (stencil is point-symmetric)
    full = torch.fft.irfft2(torch.fft.rfft2(imp, s=(L, L)) * torch.fft.rfft2(logk, s=(L, L)), s=(L, L))
    logT = full[r:r + N, r:r + N].clamp(max=0.0)
    C = 1 - torch.exp(logT)
    coords = (torch.arange(N, device=dev, dtype=torch.float64) - pad) * h
    Y2, Y1 = torch.meshgrid(coords, coords, indexing="ij")
    tol = 1e-12
    target = ((Y1 >= -tol) & (Y2 >= -tol) & (Y1 + Y2 <= 1 + tol)).double()
    return losses(C, target, h * h, 0.5)


def part_a(dev):
    res = {}
    for n in [1, 2, 4, 8, 16, 32, 64]:
        m = 48 if n <= 4 else (24 if n <= 16 else 12)
        rows = [dict(kappa=float(k), **plane_patch(n, k, 1.0, m, dev)) for k in KAPPAS]
        res[n] = rows
        best = {c: rows[int(np.argmin([r[c] for r in rows]))]["kappa"] for c in ["mse", "bce", "l1"]}
        print(f"[plane] n={n:3d} faces={n * n:5d}  argmin kappa: {best}")
    # opacity x kappa for a single triangle and a 16x16 patch
    opac = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0]
    grid = {}
    for n in [1, 16]:
        g = np.array([[plane_patch(n, k, o, 48 if n == 1 else 24, dev)["mse"] for k in KAPPAS] for o in opac])
        i, j = np.unravel_index(np.argmin(g), g.shape)
        grid[n] = dict(opacities=opac, kappas=KAPPAS.tolist(), mse=g.tolist(), best=(opac[i], float(KAPPAS[j])))
        print(f"[plane] n={n}: joint MSE optimum (o, kappa) = {grid[n]['best']}")
    return res, grid


# ------------------------------------------------------------------ (b) gsplat rendering of a flat patch
def equilateral_patch(n):
    """Vertices/faces of an equilateral triangle (edge n) subdivided into n^2 unit faces, in the plane z=0."""
    verts, idx = [], {}
    for j in range(n + 1):
        for i in range(n + 1 - j):
            idx[(i, j)] = len(verts)
            verts.append([i + 0.5 * j, j * math.sqrt(3) / 2, 0.0])
    faces = []
    for j in range(n):
        for i in range(n - j):
            faces.append([idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]])
            if i + j < n - 1:
                faces.append([idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]])
    return np.array(verts), np.array(faces)


def hard_reference(verts, faces, colors, px, W, H, x0, y0, ss=16):
    """Box-filtered (ss x ss supersampled) hard rasterisation. Returns rgb [H,W,3] and coverage [H,W]."""
    sub = (np.arange(ss) + 0.5) / ss
    xs = (np.arange(W)[:, None] + sub[None]).reshape(-1)
    ys = (np.arange(H)[:, None] + sub[None]).reshape(-1)
    X, Y = np.meshgrid(xs / px + x0, ys / px + y0)
    rgb = np.zeros(X.shape + (3,))
    cov = np.zeros(X.shape)
    for f, c in zip(faces, colors):
        a, b, d = verts[f, :2]
        v0, v1, v2 = b - a, d - a, np.stack([X - a[0], Y - a[1]], -1)
        den = v0[0] * v1[1] - v1[0] * v0[1]
        l1 = (v2[..., 0] * v1[1] - v1[0] * v2[..., 1]) / den
        l2 = (v0[0] * v2[..., 1] - v2[..., 0] * v0[1]) / den
        inside = (l1 >= 0) & (l2 >= 0) & (l1 + l2 <= 1) & (cov == 0)
        rgb[inside] = c
        cov[inside] = 1
    rgb = rgb.reshape(H, ss, W, ss, 3).mean((1, 3))
    cov = cov.reshape(H, ss, W, ss).mean((1, 3))
    return rgb, cov


def part_b(dev, n=12, sizes=(1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 16.0)):
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "closed-form-gmr"))
    from gmr_conversion import closed_form
    from gsplat import rasterization
    rs = np.random.RandomState(0)
    V, Fc = equilateral_patch(n)
    cols = rs.rand(len(Fc), 3)
    Vt = torch.tensor(V, dtype=torch.float32, device=dev)
    Ft = torch.tensor(Fc, dtype=torch.long, device=dev)
    Ct = torch.tensor(cols, dtype=torch.float32, device=dev)
    out = {}
    for px in sizes:  # pixels per face edge
        margin = 4.0
        W = int(math.ceil((n + 2 * margin) * px))
        H = int(math.ceil((n * math.sqrt(3) / 2 + 2 * margin) * px))
        x0 = y0 = -margin
        ref_rgb, ref_cov = hard_reference(V, Fc, cols, px, W, H, x0, y0, ss=max(4, int(round(32 / px))))
        ref_rgb_t = torch.tensor(ref_rgb, dtype=torch.float32, device=dev)
        ref_cov_t = torch.tensor(ref_cov, dtype=torch.float32, device=dev)
        # orthographic camera looking down -z at the plane; pixel = px * world unit
        view = torch.eye(4, device=dev)
        view[2, 3] = 10.0
        K = torch.tensor([[px, 0, -x0 * px], [0, px, -y0 * px], [0, 0, 1]], dtype=torch.float32, device=dev)
        rows = []
        for k in KAPPAS:
            m, c, rgb, _ = closed_form(Vt, Ft, Ct, kappa=float(k), short_z=1e-4)
            img, alpha, _ = rasterization(means=m, quats=None, scales=None, covars=c,
                                          opacities=torch.ones(len(m), device=dev), colors=rgb,
                                          viewmats=view[None], Ks=K[None], width=W, height=H,
                                          camera_model="ortho", packed=True)
            rows.append(dict(kappa=float(k), rgb_mse=float(F.mse_loss(img[0], ref_rgb_t)),
                             alpha_mse=float(F.mse_loss(alpha[0, ..., 0], ref_cov_t))))
        bk_rgb = rows[int(np.argmin([r["rgb_mse"] for r in rows]))]["kappa"]
        bk_a = rows[int(np.argmin([r["alpha_mse"] for r in rows]))]["kappa"]
        face_px2 = math.sqrt(3) / 4 * px ** 2
        print(f"[gsplat] edge={px:5.1f}px  face={face_px2:6.1f}px^2  argmin kappa: rgb {bk_rgb:5.2f}  alpha {bk_a:5.2f}")
        out[px] = dict(face_px2=face_px2, rows=rows, best_rgb=bk_rgb, best_alpha=bk_a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="ab")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(OUT, exist_ok=True)
    res = {}
    if "a" in args.part:
        res["plane"], res["opacity_grid"] = part_a(dev)
    if "b" in args.part:
        res["gsplat_patch"] = part_b(dev)
    json.dump(res, open(os.path.join(OUT, f"footprint_{args.part}.json"), "w"), indent=1)
    print("saved", OUT)


if __name__ == "__main__":
    main()
