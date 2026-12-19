"""Qualitative comparison figure: ground truth vs. the released GMR and the closed form at several kernel scales.

Row 1: shaded render of each mesh (same orthographic camera, same light).
Row 2: a close-up of the same renders (re-rendered at higher magnification).
Row 3: each reconstruction coloured by its vertices' distance to the ground-truth surface (shared colour scale).

Uses the saved meshes in results/runs/*/mesh_final.ply and the ground-truth .glb (the processed Objaverse model
from GMR's data download), so it needs no GPU, no gsplat and no pytorch3d: numpy, scipy, trimesh and matplotlib.

    python experiments/make_comparison.py
    python experiments/make_comparison.py --view 35,20 --zoom 0.58,0.70,0.98,0.99 --gt path/to/model.glb

The renderer is a small z-buffer rasteriser written in numpy (no OpenGL), so it behaves the same on every machine.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from make_figures import TEXT, TEXT2  # noqa: E402  (also applies the paper's matplotlib style)

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RUNS = os.path.join(BA, "results", "runs")
OUT = os.path.join(BA, "ExtendedAbstract", "img")
GT_DEFAULT = os.path.join(HERE, "ground-truth")

# (run folder, label). Same mesh level and resolution (ico6, r1) everywhere, so only the conversion / kappa differ.
METHODS = [
    ("baseline_gmr_original_ico6_s0", "Released GMR (eigh)\n$\\kappa_{\\mathrm{GMR}}=3.31$"),
    ("sweep_closed_k3.31_ico6_r1_o1_s0", "Closed form\n$\\kappa_{\\mathrm{GMR}}=3.31$"),
    ("sweep_closed_k1.5_ico6_r1_o1_s0", "Closed form\n$\\kappa=1.5$"),
    ("sweep_closed_k0.5_ico6_r1_o1_s0", "Closed form\n$\\kappa=0.5$"),
]

# Sequential blue ramp (steps 100 -> 700 of the palette used in fig_footprint): light = small error.
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
MESH_GREY = np.array([0.80, 0.80, 0.80])
DEFAULT_ZOOM = "0.58,0.70,0.98,0.99"   # right foot; x0,y0,x1,y1 as fractions of the cropped panel (default --view)


# ------------------------------------------------------------------ geometry
def load_gt(path):
    """Ground-truth mesh in the frame the runs were evaluated in (glTF Y-up -> Blender Z-up, as in gmr_runner)."""
    import trimesh
    if os.path.isdir(path):
        hits = glob.glob(os.path.join(path, "*.glb"))
        if not hits:
            sys.exit(f"no .glb in {path}; pass --gt <file.glb>")
        path = hits[0]
    m = trimesh.load(path, force="mesh")
    v = np.asarray(m.vertices, dtype=np.float64)
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    return trimesh.Trimesh(v, np.asarray(m.faces), process=False)


def load_run(name):
    import trimesh
    m = trimesh.load(os.path.join(RUNS, name, "mesh_final.ply"), process=False)
    res = json.load(open(os.path.join(RUNS, name, "result.json")))
    return trimesh.Trimesh(np.asarray(m.vertices, np.float64), np.asarray(m.faces), process=False), res


def dist_to_surface(points, ref, n_samples=3_000_000, seed=0):
    """Distance from each point to the reference surface, via a KD-tree on dense surface samples.

    The sample spacing (~sqrt(area / n)) is far below the reconstruction error, so this matches the exact
    point-to-triangle distance closely and needs no extra dependency.
    """
    import trimesh
    from scipy.spatial import cKDTree
    samples, _ = trimesh.sample.sample_surface(ref, n_samples, seed=np.random.RandomState(seed))
    samples = np.concatenate([samples, ref.vertices])
    d, _ = cKDTree(samples).query(points, workers=-1)
    return d


def vertex_normals(v, f):
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # area-weighted
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------ camera + rasteriser
def camera(az_deg, el_deg):
    """Rows: right, up, towards-viewer, for a camera looking at the origin (Z up, az from +X towards +Y...
    measured so that az=0 looks along +Y, i.e. from the -Y side, as Blender's front view)."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    back = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])  # camera position direction
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    return np.stack([right, up, back])


def rasterize(xy, depth, faces, H, W, max_frag=20_000_000):
    """Z-buffer rasteriser. xy: (V,2) pixel coords, depth: (V,) larger = closer. Returns face id (-1 = empty)
    and barycentric coordinates per pixel. Triangles are bucketed by bounding-box size and rasterised in batches.
    """
    tri = xy[faces]                                   # (F,3,2)
    z = depth[faces]                                  # (F,3)
    lo = np.floor(tri.min(1)).astype(np.int64)
    hi = np.ceil(tri.max(1)).astype(np.int64)
    lo = np.clip(lo, 0, [W - 1, H - 1])
    hi = np.clip(hi, 0, [W - 1, H - 1])
    size = (hi - lo).max(1) + 1
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok = (np.abs(area) > 1e-12) & (tri.max(1) >= 0).all(1) & (tri[:, :, 0].min(1) < W) & (tri[:, :, 1].min(1) < H)

    best_z = np.full(H * W, -np.inf)
    best_f = np.full(H * W, -1, np.int64)
    best_b = np.zeros((H * W, 3))
    buckets = 2 ** np.ceil(np.log2(np.maximum(size, 1))).astype(np.int64)
    for s in np.unique(buckets[ok]):
        ids = np.nonzero(ok & (buckets == s))[0]
        oy, ox = np.mgrid[0:s, 0:s]
        ox, oy = ox.ravel(), oy.ravel()
        step = max(1, max_frag // (s * s))
        for i0 in range(0, len(ids), step):
            fi = ids[i0:i0 + step]
            px = lo[fi, 0:1] + ox[None]               # (n, s*s)
            py = lo[fi, 1:2] + oy[None]
            inb = (px <= hi[fi, 0:1]) & (py <= hi[fi, 1:2])
            cx, cy = px + 0.5, py + 0.5               # pixel centres
            A, B, C, ar = a[fi], b[fi], c[fi], area[fi][:, None]
            w0 = ((B[:, 0:1] - cx) * (C[:, 1:2] - cy) - (B[:, 1:2] - cy) * (C[:, 0:1] - cx)) / ar
            w1 = ((C[:, 0:1] - cx) * (A[:, 1:2] - cy) - (C[:, 1:2] - cy) * (A[:, 0:1] - cx)) / ar
            w2 = 1.0 - w0 - w1
            inside = inb & (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            r, k = np.nonzero(inside)
            if len(r) == 0:
                continue
            bw = np.stack([w0[r, k], w1[r, k], w2[r, k]], 1)
            zz = (bw * z[fi[r]]).sum(1)
            pix = py[r, k] * W + px[r, k]
            # keep the closest fragment per pixel within this batch, then merge with the buffer
            order = np.lexsort((-zz, pix))
            pix, zz, bw, ff = pix[order], zz[order], bw[order], fi[r[order]]
            first = np.ones(len(pix), bool)
            first[1:] = pix[1:] != pix[:-1]
            pix, zz, bw, ff = pix[first], zz[first], bw[first], ff[first]
            win = zz > best_z[pix]
            pix = pix[win]
            best_z[pix], best_f[pix], best_b[pix] = zz[win], ff[win], bw[win]
    return best_f.reshape(H, W), best_b.reshape(H, W, 3)


def render(mesh, R, scale, center, H, W, vcolor=None, ss=2, look=(0.0, 0.0)):
    """Shaded RGBA image of the mesh. vcolor: optional (V,3) per-vertex colour (else uniform grey).
    Orthographic projection, `scale` pixels per unit, image centred on camera-space point `look`;
    ss x ss supersampling for anti-aliasing."""
    v = np.asarray(mesh.vertices) - center
    f = np.asarray(mesh.faces)
    cam = v @ R.T                                     # (x right, y up, z towards viewer)
    Hs, Ws = H * ss, W * ss
    xy = np.stack([(cam[:, 0] - look[0]) * scale * ss + Ws / 2, -(cam[:, 1] - look[1]) * scale * ss + Hs / 2], 1)
    fid, bary = rasterize(xy, cam[:, 2], f, Hs, Ws)
    mask = fid >= 0
    fm, bm = fid[mask], bary[mask]

    n = (vertex_normals(v, f) @ R.T)[f[fm]]           # camera-space normals at the three corners
    n = (bm[:, :, None] * n).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    n[n[:, 2] < 0] *= -1                              # two-sided lighting
    key = np.array([-0.45, 0.55, 0.70]); key /= np.linalg.norm(key)
    fill = np.array([0.6, -0.2, 0.75]); fill /= np.linalg.norm(fill)
    diff = np.clip(n @ key, 0, None)
    shade_full = 0.25 + 0.60 * diff + 0.15 * np.clip(n @ fill, 0, None)
    if vcolor is None:
        col = MESH_GREY[None] * shade_full[:, None]
    else:
        col = (bm[:, :, None] * vcolor[f[fm]]).sum(1)
        col = col * (0.72 + 0.28 * diff)[:, None]    # light shading only, so lightness still reads as error

    img = np.zeros((Hs, Ws, 4))
    img[mask, :3] = np.clip(col, 0, 1)
    img[mask, 3] = 1.0
    img = img.reshape(H, ss, W, ss, 4).mean((1, 3))  # box-filter downsample
    rgb = img[..., :3] / np.maximum(img[..., 3:], 1e-6)
    return np.concatenate([rgb, img[..., 3:]], -1)


def over_white(rgba):
    return rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])


# ------------------------------------------------------------------ figure
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="35,20", help="azimuth,elevation in degrees")
    ap.add_argument("--res", type=int, default=1200, help="render size in pixels (longest side, before cropping)")
    ap.add_argument("--gt", default=GT_DEFAULT, help="ground-truth .glb, or a folder containing it")
    ap.add_argument("--zoom", default=DEFAULT_ZOOM, help="x0,y0,x1,y1 in [0,1] of the cropped panel; 'none' drops the close-up row")
    ap.add_argument("--vmax", type=float, default=None, help="top of the colour scale (default: p95 of all)")
    ap.add_argument("--width", type=float, default=7.16, help="figure width in inches (7.16 = IEEE two columns)")
    ap.add_argument("--name", default="fig_comparison")
    args = ap.parse_args()

    print("loading meshes")
    ref = load_gt(args.gt)
    runs = [(load_run(name), label) for name, label in METHODS]

    print("distances to the ground truth")
    dists = [dist_to_surface(m.vertices, ref) for (m, _), _ in runs]
    vmax = args.vmax or float(np.percentile(np.concatenate(dists), 95))

    az, el = (float(x) for x in args.view.split(","))
    R = camera(az, el)
    lo, hi = ref.bounds
    center = 0.5 * (lo + hi)
    radius = np.linalg.norm(hi - lo) / 2
    H = W = args.res
    scale = 0.5 * args.res / (radius * 1.02)

    print("rendering")
    shaded = [render(ref, R, scale, center, H, W)]
    errimg = [None]
    for ((m, _), _), d in zip(runs, dists):
        shaded.append(render(m, R, scale, center, H, W))
        errimg.append(render(m, R, scale, center, H, W, vcolor=ERR_CMAP(np.clip(d / vmax, 0, 1))[:, :3]))

    # one crop for every panel: the union of all silhouettes, plus a small margin
    alpha = np.max([s[..., 3] for s in shaded], 0) > 0.01
    ys, xs = np.nonzero(alpha)
    pad = int(0.02 * args.res)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, H)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, W)
    crop = lambda im: None if im is None else over_white(im[y0:y1, x0:x1])  # noqa: E731
    shaded = [crop(s) for s in shaded]
    errimg = [crop(e) for e in errimg]
    ch, cw = shaded[0].shape[:2]

    # close-ups are rendered again at higher magnification, not upscaled
    zoom = None if args.zoom in ("", "none") else [float(t) for t in args.zoom.split(",")]
    closeups = []
    if zoom:
        zx0, zy0, zx1, zy1 = zoom[0] * cw, zoom[1] * ch, zoom[2] * cw, zoom[3] * ch
        mag = min(args.res / (zx1 - zx0), args.res / (zy1 - zy0)) * cw / args.res
        zw, zh = int(round((zx1 - zx0) * mag)), int(round((zy1 - zy0) * mag))
        px, py = x0 + 0.5 * (zx0 + zx1), y0 + 0.5 * (zy0 + zy1)         # centre in full-render pixels
        look = ((px - W / 2) / scale, -(py - H / 2) / scale)
        print(f"rendering close-ups ({mag:.1f}x)")
        for m in [ref] + [m for (m, _), _ in runs]:
            closeups.append(over_white(render(m, R, scale * mag, center, zh, zw, look=look)))

    ncol = len(shaded)
    panel_w = args.width / ncol
    full_h = panel_w * ch / cw
    zoom_h = panel_w * zh / zw if zoom else 0.0
    gap = 0.04
    title_h, foot_h, cbar_h = 0.30, 0.17, 0.40
    # top to bottom: titles | shaded | close-up | error map | CD + time | colour bar
    heights = [title_h, full_h, (zoom_h + gap) if zoom else 0.0, full_h + gap, foot_h, cbar_h]
    fig_h = sum(heights)
    fig = plt.figure(figsize=(args.width, fig_h))

    def ax_at(row, c, h):
        top = fig_h - sum(heights[:row])
        return fig.add_axes([c / ncol + 0.004, (top - h) / fig_h, 1 / ncol - 0.008, h / fig_h])

    titles = ["Ground truth"] + [label for _, label in runs]
    foot = [f"{len(ref.faces) / 1e6:.1f}M faces"] + [
        f"CD {1e4 * r['chamfer']:.2f}  ·  {r['train_time_s']:.0f} s" for (_, r), _ in runs]
    for c in range(ncol):
        a = ax_at(1, c, full_h)
        a.imshow(shaded[c], interpolation="lanczos")
        a.set_title(titles[c], fontsize=7, color=TEXT, pad=2, linespacing=1.1)
        if zoom and c == 0:
            a.add_patch(plt.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, fill=False, ec=TEXT, lw=0.6))
        a.axis("off")

        if zoom:
            a = ax_at(2, c, zoom_h)
            a.imshow(closeups[c], interpolation="lanczos")
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.6); sp.set_color(TEXT if c == 0 else TEXT2)

        if errimg[c] is not None:
            a = ax_at(3, c, full_h)
            a.imshow(errimg[c], interpolation="lanczos")
            a.axis("off")
        a = ax_at(4, c, foot_h)
        a.text(0.5, 0.5, foot[c], transform=a.transAxes, ha="center", va="center", fontsize=6.5, color=TEXT2)
        a.axis("off")

    # colour bar under the error row, spanning the method columns
    cax = fig.add_axes([1.6 / ncol, 0.30 / fig_h, (ncol - 2.2) / ncol, 0.07 / fig_h])
    sm = plt.cm.ScalarMappable(cmap=ERR_CMAP, norm=plt.Normalize(0, 1e3 * vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6.5, length=2, width=0.5, pad=1)
    cb.set_label(r"distance to ground truth ($\times10^{-3}$)", fontsize=6.5, color=TEXT2, labelpad=1)

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, args.name + ".pdf"), dpi=400)
    fig.savefig(os.path.join(OUT, args.name + ".png"), dpi=250)
    print(f"saved {os.path.join(OUT, args.name)}.pdf / .png  (error scale 0..{vmax:.4g})")
    for ((_, res), label), d in zip(runs, dists):
        print(f"  {label.replace(chr(10), ' '):45s} mean vertex dist {d.mean():.4g}  p95 {np.percentile(d, 95):.4g}"
              f"  CD {1e4 * res['chamfer']:.2f}")


if __name__ == "__main__":
    main()
