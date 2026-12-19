"""Reproducible runner around the released GMR code (Gaussian-Mesh-Renderer/main.py).

The GMR scene class, data loading, losses, optimizers and schedule are imported
from main.py unchanged. This file only adds:
  * a switch between GMR's eigendecomposition conversion and the closed form,
  * a free covariance scale kappa, opacity o and mesh level,
  * evaluation (Chamfer distance, normal consistency, PSNR/SSIM, silhouette IoU),
  * timing and a JSON result file.

Run inside the MSVC env (gsplat JIT):  experiments\\vsrun.cmd .venv\\Scripts\\python.exe experiments\\gmr_runner.py --kappa 1
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import gsplat.cuda._backend  # noqa: F401  (load/compile the CUDA extension before main.py edits CUDA_PATH)
from gsplat import rasterization

HERE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.dirname(HERE)
GMR_DIR = os.path.join(BA, "Gaussian-Mesh-Renderer")
sys.path.insert(0, os.path.join(BA, "closed-form-gmr"))
from gmr_conversion import KAPPA_GMR, closed_form, gmr_original  # noqa: E402

_env_keys = ["CUDA_PATH", "PATH", "INCLUDE", "LIB", "TORCH_CUDA_ARCH_LIST"]
_saved = {k: os.environ.get(k) for k in _env_keys}
sys.path.insert(0, GMR_DIR)
import main as gmr  # noqa: E402

for k, v in _saved.items():  # main.py hard-codes a CUDA 12.5 path; undo that
    if v is None:
        os.environ.pop(k, None)
    else:
        os.environ[k] = v
gmr.laplacian_mode = "uniform"

from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency  # noqa: E402
from pytorch3d.renderer import TexturesVertex  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402


class Scene(gmr.blender_scene3D_mesh3dGS_subdivide_full_rand):
    """GMR scene with a configurable conversion. Everything else is inherited."""

    def configure(self, conversion="gmr", kappa=None, opacity=1.0, short_z=1e-3, skip_zero_losses=False,
                  w_normal=0.0):
        self.conversion, self.kappa, self.opacity = conversion, kappa, opacity
        self.short_z, self.skip_zero_losses, self.w_normal = short_z, skip_zero_losses, w_normal

    def current_mesh(self):
        verts = self.init_mesh.verts_packed() + self.init_mesh_verts_offsets
        colors = self.colors_offsets_activation(self.init_mesh_verts_colors)
        return verts, self.init_mesh.faces_packed(), colors

    def gaussians(self, verts, faces, colors, mesh=None):
        if self.conversion == "gmr":
            # identical math to main.py (uses pytorch3d face normals like the original)
            normals = mesh.faces_normals_packed() if mesh is not None else None
            return gmr_original(verts, faces, colors, kappa=self.kappa, short_z=self.short_z, normals=normals)
        k = KAPPA_GMR if self.kappa is None else self.kappa
        return closed_form(verts, faces, colors, kappa=k, short_z=self.short_z)

    def render_mesh_loss_batch_rand(self, indices, laplacian_mode="uniform"):
        verts, faces, colors = self.current_mesh()
        mesh_new = Meshes(verts=[verts], faces=[faces], textures=TexturesVertex(verts_features=[colors]))
        means, covars, rgb, _ = self.gaussians(verts, faces, colors, mesh_new)
        loss_edge = mesh_edge_loss(mesh_new)
        if self.skip_zero_losses and self.w_normal == 0.0:
            loss_normal = torch.zeros((), device=self.device)
        else:
            loss_normal = mesh_normal_consistency(mesh_new)
        loss_lap = mesh_laplacian_smoothing(mesh_new, method=laplacian_mode)
        return self.rasterize(means, covars, rgb, indices) + (loss_edge, loss_normal, loss_lap)

    def rasterize(self, means, covars, rgb, indices, width=None, height=None, K=None):
        poses = torch.tensor(self.poses[indices.cpu().numpy()], dtype=torch.float32, device=self.device)
        K = torch.tensor(self.intrinsic_mat if K is None else K, dtype=torch.float32, device=self.device)
        n = means.shape[0]
        colors, alphas, _ = rasterization(
            means=means, opacities=torch.full((n,), float(self.opacity), device=self.device),
            colors=rgb, covars=covars, quats=None, scales=None, viewmats=poses,
            Ks=K.repeat(len(indices), 1, 1), width=width or self.img_width, height=height or self.img_height,
            render_mode="RGB+D", packed=True, sparse_grad=False, channel_chunk=32, tile_size=32,
            near_plane=0.01, far_plane=1e10)
        return colors[..., :3], alphas, colors[..., 3], None


# ------------------------------------------------------------------ training (mirrors main.py)
def train(scene, args, log):
    epochs = int(400 * (25 // args.sub_batch_num) * args.more_training)
    _, offset_state = gmr.calculate_geometric_subdivide_epochs(epochs, num_subdivide=2, ratio=3 / 4, x=1.5)
    n_img = scene.num_imgs
    bs = n_img // args.sub_batch_num if args.batch_size is None else args.batch_size
    gt_rgb = scene.gt_tensor
    w = dict(sil=2.0, sil_edge=1.0, sil_lap=5.0, sil_normal=0.0, rgb=1.0, edge=1.0, normal=0.0, lap=5.0)
    loss_curve, it_times = [], []
    torch.cuda.synchronize()
    t0 = time.time()
    it = 0
    for epoch in range(epochs):
        perm = torch.randperm(n_img, device=scene.device)
        te = time.time()
        tot = 0.0
        for s in range(0, n_img, bs):
            idx = perm[s:s + bs]
            scene.optimizer_verts.zero_grad()
            scene.optimizer_color.zero_grad()
            img, alpha, _, _, l_edge, l_normal, l_lap = scene.render_mesh_loss_batch_rand(idx)
            l_rgb = F.mse_loss(img, gt_rgb[idx])
            gt_mask = scene.gt_mask_tensor[idx]
            if args.sil_loss == "bce":
                l_sil = F.binary_cross_entropy(alpha.clamp(1e-6, 1 - 1e-6), gt_mask)
            else:
                l_sil = F.mse_loss(alpha, gt_mask)
            if epoch < offset_state:
                loss = w["sil"] * l_sil + w["sil_edge"] * l_edge + w["sil_lap"] * l_lap + w["sil_normal"] * l_normal
            else:
                loss = (w["rgb"] * l_rgb + 0.5 * w["sil"] * l_sil + w["edge"] * l_edge + w["normal"] * l_normal
                        + w["lap"] * l_lap)
            loss.backward()
            scene.optimizer_verts.step()
            scene.optimizer_color.step()
            tot += float(l_rgb.detach())
            it += 1
        torch.cuda.synchronize()
        it_times.append((time.time() - te) / math.ceil(n_img / bs))
        loss_curve.append(tot / math.ceil(n_img / bs))
        if (epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0:
            log(f"epoch {epoch:4d}  rgb_mse {loss_curve[-1]:.5f}  it/s {1 / it_times[-1]:.1f}  elapsed {time.time() - t0:.0f}s")
    torch.cuda.synchronize()
    return dict(train_time_s=time.time() - t0, iterations=it, epochs=epochs, batch_size=bs,
                mean_iter_ms=1000 * float(np.mean(it_times[1:])), loss_curve=loss_curve)


# ------------------------------------------------------------------ evaluation
def load_gt_mesh(root, transform="yup2zup"):
    import trimesh
    m = trimesh.load(glob.glob(os.path.join(root, "processed_models", "*.glb"))[0], force="mesh")
    v = np.asarray(m.vertices, dtype=np.float64)
    if transform == "yup2zup":  # glTF (Y up) -> Blender (Z up)
        v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
    return trimesh.Trimesh(v, np.asarray(m.faces), process=False)


def chamfer_nc(pred, gt, n=200_000, seed=0):
    """Chamfer (sum of both mean squared NN distances) and normal consistency (mean |cos|)."""
    import trimesh
    from scipy.spatial import cKDTree
    rs = np.random.RandomState(seed)
    pp, pf = trimesh.sample.sample_surface(pred, n, seed=rs)
    gp, gf = trimesh.sample.sample_surface(gt, n, seed=rs)
    pn, gn = pred.face_normals[pf], gt.face_normals[gf]
    d_pg, i_pg = cKDTree(gp).query(pp, workers=-1)
    d_gp, i_gp = cKDTree(pp).query(gp, workers=-1)
    cd = float(np.mean(d_pg ** 2) + np.mean(d_gp ** 2))
    nc = float(0.5 * (np.abs((pn * gn[i_pg]).sum(1)).mean() + np.abs((gn * pn[i_gp]).sum(1)).mean()))
    return cd, nc, float(np.mean(d_pg) + np.mean(d_gp))


@torch.no_grad()
def evaluate(scene, gt_mesh, args):
    import trimesh
    from skimage.metrics import structural_similarity
    verts, faces, colors = scene.current_mesh()
    mesh = Meshes(verts=[verts], faces=[faces])
    pred = trimesh.Trimesh(verts.cpu().numpy(), faces.cpu().numpy(), process=False)
    cd, nc, cd_l1 = chamfer_nc(pred, gt_mesh)
    means, covars, rgb, _ = scene.gaussians(verts, faces, colors, mesh)
    psnr, ssim, iou = [], [], []
    for i in range(scene.num_imgs):
        idx = torch.tensor([i], device=scene.device)
        img, alpha, _, _ = scene.rasterize(means, covars, rgb, idx)
        img = img[0].clamp(0, 1)
        gt = scene.gt_tensor[i]
        psnr.append(float(-10 * torch.log10(F.mse_loss(img, gt))))
        if i % args.ssim_every == 0:
            ssim.append(structural_similarity(img.cpu().numpy(), gt.cpu().numpy(), channel_axis=2, data_range=1.0))
        a, m = alpha[0, ..., 0] > 0.5, scene.gt_mask_tensor[i, ..., 0] > 0.5
        iou.append(float((a & m).sum() / (a | m).sum()))
    return dict(chamfer=cd, chamfer_l1=cd_l1, normal_consistency=nc, psnr=float(np.mean(psnr)),
                ssim=float(np.mean(ssim)), sil_iou=float(np.mean(iou)), n_faces=int(faces.shape[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", default="other_e572_Black")
    ap.add_argument("--conversion", choices=["gmr", "closed"], default="closed")
    ap.add_argument("--kappa", type=float, default=None, help="None = GMR area rule (6 sqrt3 / pi)")
    ap.add_argument("--opacity", type=float, default=1.0)
    ap.add_argument("--short_z", type=float, default=1e-3)
    ap.add_argument("--ico_level", type=int, default=6)
    ap.add_argument("--resize_ratio", type=float, default=1.0)
    ap.add_argument("--sub_batch_num", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--more_training", type=float, default=1.0)
    ap.add_argument("--sil_loss", choices=["mse", "bce"], default="mse")
    ap.add_argument("--skip_zero_losses", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ssim_every", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(BA, "results", "runs"))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    kname = "area" if args.kappa is None else f"{args.kappa:g}"
    name = args.tag or f"{args.object}_{args.conversion}_k{kname}_o{args.opacity:g}_ico{args.ico_level}_r{args.resize_ratio:g}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "log.txt"), "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"config: {vars(args)}")
    root = os.path.join(GMR_DIR, "github_cache", "Objaverse", args.object)
    device = torch.device("cuda:0")
    scene = Scene(root, 5e-4, 5e-4, 0.8, args.ico_level, device, True, True, resize_ratio=args.resize_ratio)
    scene.configure(args.conversion, args.kappa, args.opacity, args.short_z, args.skip_zero_losses)
    torch.cuda.reset_peak_memory_stats()
    tr = train(scene, args, log)
    tr["peak_mem_MB"] = torch.cuda.max_memory_allocated() / 2 ** 20
    log(f"train done: {tr['train_time_s']:.0f}s, {tr['mean_iter_ms']:.1f} ms/iter")
    gt_mesh = load_gt_mesh(root)
    ev = evaluate(scene, gt_mesh, args)
    log(f"eval: {json.dumps(ev)}")
    verts, faces, _ = scene.current_mesh()
    scene.save_mesh(os.path.join(out, "mesh_final.ply"))
    res = dict(config=vars(args), kappa_effective=KAPPA_GMR if args.kappa is None else args.kappa, **ev,
               **{k: v for k, v in tr.items() if k != "loss_curve"})
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=2)
    np.save(os.path.join(out, "loss_curve.npy"), np.array(tr["loss_curve"]))
    log("saved " + out)


if __name__ == "__main__":
    main()
