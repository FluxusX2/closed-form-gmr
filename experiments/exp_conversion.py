"""RQ3: closed-form conversion vs GMR's eigendecomposition conversion.

1. exactness   : closed form vs the *actual* main.py method (float64)
2. robustness  : per-face float32 gradient error vs float64 reference, against the eigenvalue gap
3. speed       : forward+backward of the conversion alone, F = 20k ... 1.3M faces
4. iteration   : full GMR training iteration, ablating conversion and regularisers
Run inside experiments\\vsrun.cmd (gsplat).
"""
import json
import math
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "closed-form-gmr"))
import gmr_runner as R  # noqa: E402  (imports main.py with env restore)
from gmr_conversion import KAPPA_GMR, closed_form, gmr_original  # noqa: E402
from pytorch3d.renderer import TexturesVertex  # noqa: E402
from pytorch3d.structures import Meshes  # noqa: E402
from pytorch3d.utils import ico_sphere  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "results", "conversion")
dev = torch.device("cuda")


def main_py_method(verts, faces, colors):
    """Call GMR's own mesh_facets_to_3d_covars without running the scene constructor."""
    cls = R.gmr.blender_scene3D_mesh3dGS_subdivide_full_rand
    dummy = object.__new__(cls)
    mesh = Meshes(verts=[verts], faces=[faces], textures=TexturesVertex(verts_features=[colors]))
    return cls.mesh_facets_to_3d_covars(dummy, mesh)


def sphere(level, jitter=0.0, seed=0, dtype=torch.float64):
    m = ico_sphere(level, dev)
    v = m.verts_packed().to(dtype) * 0.8
    if jitter > 0:
        g = torch.Generator(device=dev).manual_seed(seed)
        v = v + jitter * torch.randn(v.shape, device=dev, dtype=dtype, generator=g) * (0.8 * 0.6 / 2 ** level)
    return v, m.faces_packed()


def rel_eig_gap(verts, faces):
    _, cov, _, _ = closed_form(verts.double(), faces, kappa=1.0, short_z=0.0)
    ev = torch.linalg.eigvalsh(cov.cpu())[:, 1:].to(verts.device)  # CPU: CUDA eigh needs ~0.5 MB/matrix in fp64
    return ((ev[:, 1] - ev[:, 0]) / ev[:, 1]).float()


def exactness():
    out = {}
    for name, jit in [("icosphere6", 0.0), ("icosphere6_jitter", 0.3)]:
        v, f = sphere(6, jit)
        v, f = v.cpu(), f.cpu()   # float64 CUDA eigh would need ~41 GB workspace for 81,920 matrices
        c = torch.rand_like(v)
        m0, S0, c0, _ = main_py_method(v, f, c)
        m1, S1, c1, _ = closed_form(v, f, c, kappa=KAPPA_GMR, short_z=1e-3)
        _, S2, _, _ = gmr_original(v, f, c, normals=None)   # same algorithm with exact float64 normals
        rel = lambda a, b: ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1)).max().item()  # noqa: E731
        relS = rel(S1, S0)
        out[name] = dict(max_rel_cov_err_vs_main_py=relS, max_rel_cov_err_vs_port_exact_normals=rel(S1, S2),
                         max_mean_err=(m1 - m0).abs().max().item(), max_color_err=(c1 - c0).abs().max().item(),
                         note="main.py uses pytorch3d face normals, which are float32 even for float64 vertices")
        print(f"[exact] {name}: max rel cov err vs main.py {relS:.2e} (pytorch3d fp32 normals), "
              f"vs same algorithm with exact normals {rel(S1, S2):.2e}, mean err {out[name]['max_mean_err']:.2e}", flush=True)
    return out


def robustness():
    """Faces are made independent (each face owns its 3 vertices) so gradients are per face."""
    out = {}
    for name, jit in [("icosphere6", 0.0), ("icosphere6_jitter", 0.3)]:
        v, f = sphere(6, jit)
        fv64 = v[f].reshape(-1, 3)                                    # [3F,3]
        ff = torch.arange(fv64.shape[0], device=dev).reshape(-1, 3)
        gap = rel_eig_gap(fv64, ff)
        g = torch.Generator(device=dev).manual_seed(1)
        W = torch.randn(ff.shape[0], 3, 3, device=dev, dtype=torch.float64, generator=g)
        W = W + W.transpose(1, 2)

        def grad(fn, dtype, chunk=4096):
            gs = []
            for i0 in range(0, ff.shape[0], chunk):
                i1 = min(i0 + chunk, ff.shape[0])
                x = fv64[3 * i0:3 * i1].to(dtype).clone().requires_grad_(True)
                fl = torch.arange(3 * (i1 - i0), device=dev).reshape(-1, 3)
                _, S, _, _ = fn(x, fl, None, kappa=None if fn is gmr_original else KAPPA_GMR)
                (S * W[i0:i1].to(dtype)).sum().backward()
                gs.append(x.grad.reshape(-1, 9).double())
            return torch.cat(gs)

        ref = grad(closed_form, torch.float64)
        res = {}
        for lab, fn in [("gmr_eigh_fp32", gmr_original), ("closed_fp32", closed_form), ("gmr_eigh_fp64", gmr_original)]:
            gr = grad(fn, torch.float64 if lab.endswith("64") else torch.float32)
            err = (gr - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-30)
            bad = ~torch.isfinite(err)
            e = err[~bad].float()
            near = gap < 1e-2
            res[lab] = {"nonfinite": int(bad.sum()), "median": float(e.median()), "p99": float(e.quantile(0.99)),
                        "max": float(e.max()),
                        "max_gap_lt_1e-2": float(err[near & ~bad].max()) if near.any() else None,
                        "median_gap_lt_1e-2": float(err[near & ~bad].median()) if near.any() else None}
            print(f"[grad] {name:18s} {lab:14s} nonfinite {res[lab]['nonfinite']:5d}  median {res[lab]['median']:.1e}  "
                  f"p99 {res[lab]['p99']:.1e}  max {res[lab]['max']:.1e}  (gap<1e-2: max {res[lab]['max_gap_lt_1e-2']})")
        res["frac_gap_lt_1e-2"] = float((gap < 1e-2).float().mean())
        res["min_gap"] = float(gap.min())
        # binned error for a figure
        bins = np.logspace(-8, 0, 17)
        e_gmr = ((grad(gmr_original, torch.float32) - ref).norm(dim=1) / ref.norm(dim=1)).cpu().numpy()
        e_cf = ((grad(closed_form, torch.float32) - ref).norm(dim=1) / ref.norm(dim=1)).cpu().numpy()
        gp = gap.cpu().numpy()
        res["binned"] = [dict(lo=float(bins[i]), hi=float(bins[i + 1]), n=int(((gp >= bins[i]) & (gp < bins[i + 1])).sum()),
                              gmr_max=float(np.nanmax(e_gmr[(gp >= bins[i]) & (gp < bins[i + 1])], initial=0)),
                              closed_max=float(np.nanmax(e_cf[(gp >= bins[i]) & (gp < bins[i + 1])], initial=0)))
                         for i in range(len(bins) - 1)]
        out[name] = res
    return out


def cuda_time(fn, reps=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def speed():
    out = {}
    cf_compiled = torch.compile(closed_form)
    for level in [5, 6, 7, 8]:
        v, f = sphere(level, 0.3, dtype=torch.float32)
        c = torch.rand_like(v)
        W = torch.randn(f.shape[0], 3, 3, device=dev)
        row = dict(faces=int(f.shape[0]))
        def eigh_chunked(x, chunk=8192):
            outs = [gmr_original(x, f[i:i + chunk], c, normals=None)[1] for i in range(0, f.shape[0], chunk)]
            return None, torch.cat(outs), None, None

        for lab, fn in [("gmr_eigh", lambda x: gmr_original(x, f, c, normals=None)),
                        ("gmr_eigh_chunked", eigh_chunked),
                        ("main_py", lambda x: main_py_method(x, f, c)),
                        ("closed", lambda x: closed_form(x, f, c, kappa=KAPPA_GMR)),
                        ("closed_compiled", lambda x: cf_compiled(x, f, c, kappa=KAPPA_GMR))]:
            def fwd(fn=fn):
                with torch.no_grad():
                    fn(v)

            def fwdbwd(fn=fn):
                x = v.clone().requires_grad_(True)
                _, S, _, _ = fn(x)
                (S * W).sum().backward()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            try:
                row[lab + "_fwd_ms"] = cuda_time(fwd, reps=20 if lab != "closed" else 50)
                row[lab + "_fwdbwd_ms"] = cuda_time(fwdbwd, reps=20 if lab != "closed" else 50)
                row[lab + "_peak_extra_MB"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            except torch.OutOfMemoryError:
                row[lab + "_fwd_ms"] = row[lab + "_fwdbwd_ms"] = row[lab + "_peak_extra_MB"] = None
            except Exception as ex:  # e.g. torch.compile without Triton on Windows
                print(f"[speed] {lab} skipped: {type(ex).__name__}", flush=True)
                row[lab + "_fwd_ms"] = row[lab + "_fwdbwd_ms"] = row[lab + "_peak_extra_MB"] = None
            torch.cuda.empty_cache()
        fmt = lambda x: "OOM" if x is None else f"{x:.2f}"  # noqa: E731
        print(f"[speed] F={row['faces']:8d}  fwd+bwd ms: main.py {fmt(row['main_py_fwdbwd_ms'])}  port {fmt(row['gmr_eigh_fwdbwd_ms'])}"
              f"  port-chunked {fmt(row['gmr_eigh_chunked_fwdbwd_ms'])}  closed {fmt(row['closed_fwdbwd_ms'])}  closed+compile {fmt(row['closed_compiled_fwdbwd_ms'])}  | peak extra MB:"
              f" main.py {fmt(row['main_py_peak_extra_MB'])}  closed {fmt(row['closed_peak_extra_MB'])}", flush=True)
        out[level] = row
    return out


def iteration_ablation(n_iter=150):
    import torch.nn.functional as F
    root = os.path.join(R.GMR_DIR, "github_cache", "Objaverse", "other_e572_Black")
    scene = R.Scene(root, 5e-4, 5e-4, 0.8, 6, dev, True, True)
    gt = scene.gt_tensor
    big = sorted(((k, v.numel() * v.element_size() / 2 ** 20) for k, v in vars(scene).items() if torch.is_tensor(v) and v.is_cuda),
                 key=lambda t: -t[1])[:8]
    print(f"[iter] allocated after scene init: {torch.cuda.memory_allocated() / 2 ** 20:.0f} MB; largest scene tensors (MB): "
          + ", ".join(f"{k}={v:.0f}" for k, v in big))
    torch.cuda.reset_peak_memory_stats()
    variants = [("gmr (released)", dict(conversion="gmr")),
                ("closed form", dict(conversion="closed")),
                ("closed + skip unused normal-consistency", dict(conversion="closed", skip_zero_losses=True))]
    out = {}
    for lab, kw in variants:
        scene.configure(**kw)
        ts = []
        for it in range(n_iter + 20):
            idx = torch.randperm(scene.num_imgs, device=dev)[:10]
            torch.cuda.synchronize()
            t = time.perf_counter()
            scene.optimizer_verts.zero_grad()
            scene.optimizer_color.zero_grad()
            img, alpha, _, _, le, ln, ll = scene.render_mesh_loss_batch_rand(idx)
            loss = F.mse_loss(img, gt[idx]) + F.mse_loss(alpha, scene.gt_mask_tensor[idx]) + le + 5 * ll + 0 * ln
            loss.backward()
            scene.optimizer_verts.step()
            scene.optimizer_color.step()
            torch.cuda.synchronize()
            if it >= 20:
                ts.append(1000 * (time.perf_counter() - t))
        out[lab] = dict(median_ms=statistics.median(ts), mean_ms=float(np.mean(ts)),
                        peak_MB=torch.cuda.max_memory_allocated() / 2 ** 20)
        torch.cuda.reset_peak_memory_stats()
        print(f"[iter] {lab:42s} {out[lab]['median_ms']:.2f} ms/iter (median), peak {out[lab]['peak_MB']:.0f} MB")
    # stage costs with the released settings, measured in isolation (fwd+bwd)
    verts, faces, colors = scene.current_mesh()
    mesh = Meshes(verts=[verts.detach()], faces=[faces])
    from pytorch3d.loss import mesh_edge_loss, mesh_laplacian_smoothing, mesh_normal_consistency
    stage = {}
    for lab, fn in [("edge_loss", mesh_edge_loss), ("laplacian_uniform", lambda m: mesh_laplacian_smoothing(m, "uniform")),
                    ("normal_consistency", mesh_normal_consistency)]:
        def run(fn=fn):
            x = verts.detach().clone().requires_grad_(True)
            fn(Meshes(verts=[x], faces=[faces])).backward()
        stage[lab + "_fwdbwd_ms"] = cuda_time(run, reps=30, warm=5)
    print("[iter] regulariser costs (fwd+bwd ms):", {k: round(v, 2) for k, v in stage.items()})
    out["stages"] = stage
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = sys.argv[1] if len(sys.argv) > 1 else "ersi"
    res = {}
    for key, name, fn in [("e", "exactness", exactness), ("r", "robustness", robustness),
                          ("s", "speed", speed), ("i", "iteration", iteration_ablation)]:
        if key in parts:
            res[name] = fn()
            json.dump(res, open(os.path.join(OUT, f"conversion_{parts}.json"), "w"), indent=1)  # save after each part
    print("saved", OUT)
