"""Sequential kappa sweep with gmr_runner.py (skips runs whose result.json exists).

Run inside the MSVC env:
  experiments\\vsrun.cmd .venv\\Scripts\\python.exe experiments\\sweep.py --plan main
Then collect:  .venv\\Scripts\\python.exe experiments\\sweep.py --collect
"""
import argparse
import glob
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.dirname(HERE)
RUNS = os.path.join(BA, "results", "runs")
KGMR = 3.3079733725307525

PLANS = {
    # kappa at full resolution and the released mesh level (face edge ~2.5 px, area ~2.7 px^2)
    "main": [dict(kappa=k, ico_level=6, resize_ratio=1.0) for k in [0.5, 1.0, 1.5, 2.0, 2.5, KGMR, 5.0]],
    # same mesh, half the image resolution: 4x fewer pixels per face (footprint model predicts smaller kappa)
    "res": [dict(kappa=k, ico_level=6, resize_ratio=0.5) for k in [0.5, 1.0, 1.5, 2.0, KGMR, 5.0]],
    # coarser mesh: 4x more pixels per face (footprint model predicts larger kappa)
    "ico5": [dict(kappa=k, ico_level=5, resize_ratio=1.0) for k in [1.0, 1.5, 2.0, 2.5, KGMR, 5.0]],
    # coarse mesh: the optimum was at the grid edge (kappa=5), extend upwards
    "ico5x": [dict(kappa=k, ico_level=5, resize_ratio=1.0) for k in [8.0, 12.0]],
    # seeds for the key points
    "seeds": [dict(kappa=k, ico_level=6, resize_ratio=1.0, seed=s) for s in [1, 2] for k in [1.5, KGMR]],
}


def name_of(c):
    return (f"sweep_closed_k{c['kappa']:.3g}_ico{c['ico_level']}_r{c['resize_ratio']:g}"
            f"_o{c.get('opacity', 1.0):g}_s{c.get('seed', 0)}")


def run(plans):
    for plan in plans:
        for c in PLANS[plan]:
            tag = name_of(c)
            if os.path.exists(os.path.join(RUNS, tag, "result.json")):
                print("skip", tag, flush=True)
                continue
            cmd = [sys.executable, os.path.join(HERE, "gmr_runner.py"), "--conversion", "closed",
                   "--kappa", str(c["kappa"]), "--ico_level", str(c["ico_level"]),
                   "--resize_ratio", str(c["resize_ratio"]), "--opacity", str(c.get("opacity", 1.0)),
                   "--seed", str(c.get("seed", 0)), "--tag", tag]
            print("run", tag, flush=True)
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            tail = [ln for ln in p.stdout.splitlines() if ln.startswith(("train done", "eval"))]
            print("  ", p.returncode, *tail, flush=True)
            if p.returncode != 0:
                print(p.stderr[-2000:], flush=True)


def collect():
    rows = []
    for f in sorted(glob.glob(os.path.join(RUNS, "*", "result.json"))):
        r = json.load(open(f))
        c = r["config"]
        rows.append(dict(run=os.path.basename(os.path.dirname(f)), conversion=c["conversion"],
                         kappa=r["kappa_effective"], ico=c["ico_level"], res=c["resize_ratio"],
                         opacity=c["opacity"], seed=c["seed"], cd_e4=1e4 * r["chamfer"], nc=r["normal_consistency"],
                         psnr=r["psnr"], ssim=r["ssim"], iou=r["sil_iou"], ms_iter=r["mean_iter_ms"],
                         train_s=r["train_time_s"]))
    hdr = f"{'run':52s} {'conv':6s} {'kappa':>6s} {'ico':>3s} {'res':>4s} {'CDe4':>7s} {'NC':>6s} {'PSNR':>6s} {'SSIM':>6s} {'IoU':>6s} {'ms/it':>6s}"
    print(hdr)
    for r in rows:
        print(f"{r['run']:52s} {r['conversion']:6s} {r['kappa']:6.2f} {r['ico']:3d} {r['res']:4.2f} {r['cd_e4']:7.3f} "
              f"{r['nc']:6.4f} {r['psnr']:6.2f} {r['ssim']:6.4f} {r['iou']:6.4f} {r['ms_iter']:6.1f}")
    json.dump(rows, open(os.path.join(BA, "results", "sweep_table.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="main", help="comma-separated: " + ",".join(PLANS))
    ap.add_argument("--collect", action="store_true")
    a = ap.parse_args()
    if a.collect:
        collect()
    else:
        run(a.plan.split(","))
