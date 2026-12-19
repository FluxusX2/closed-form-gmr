"""Figures for the ISCS extended abstract (static PDF, one IEEE column wide)."""
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BA = os.path.dirname(HERE)
OUT = os.path.join(BA, "ExtendedAbstract", "img")
KGMR = 6 * math.sqrt(3) / math.pi
BLUE, ORANGE = "#257de0", "#f47230"          # categorical slots 1, 2 (validated)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42,
})


def footprint_figure():
    d = json.load(open(os.path.join(BA, "results", "footprint", "footprint_ab.json")))
    g = d["gsplat_patch"]
    px = sorted(float(k) for k in g)
    best_a = [g[str(p) if str(p) in g else f"{p}"]["best_alpha"] for p in px]
    best_c = [g[str(p) if str(p) in g else f"{p}"]["best_rgb"] for p in px]
    fig, ax = plt.subplots(figsize=(3.45, 1.75))
    for y, lab in [(1.0, r"$\kappa=1$ (moment match)"), (3 * math.sqrt(3) / math.pi, r"$1.65$ (mass match)"),
                   (KGMR, r"$\kappa_{\mathrm{GMR}}=3.31$")]:
        ax.axhline(y, color=TEXT2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.text(px[-1] * 1.08, y, lab, color=TEXT2, va="center", ha="left", fontsize=6.5)
    ax.axvline(2.5, color=TEXT2, lw=0.6, ls=":", zorder=1)
    ax.text(2.5 / 1.05, 3.42, "GMR setting", color=TEXT2, fontsize=6.5, va="bottom", ha="right")
    ax.plot(px, best_a, color=BLUE, lw=1.2, marker="o", ms=3.5, mec="white", mew=0.6, zorder=3)
    ax.plot(px, best_c, color=ORANGE, lw=1.2, marker="s", ms=3.3, mec="white", mew=0.6, zorder=3)
    # direct labels where the two series separate
    i4, i6 = px.index(4.0), px.index(6.0)
    ax.annotate("coverage", (px[i6], best_a[i6]), xytext=(-3, 5), textcoords="offset points", ha="right",
                va="bottom", color=TEXT, fontsize=6.8)
    ax.annotate("color", (px[i6], best_c[i6]), xytext=(3, -6), textcoords="offset points", ha="left",
                va="top", color=TEXT, fontsize=6.8)
    kmin = min(r["kappa"] for r in g[next(iter(g))]["rows"])
    lo = [p for p, a in zip(px, best_a) if a <= kmin + 1e-9]
    if lo:  # optimum at the grid edge: the 0.3 px^2 prefilter alone already covers the face
        xc = lo[0]
        ax.annotate(r"$\leq$" + f"{kmin:g}:\nprefilter only", (xc, kmin), xytext=(0, 6), textcoords="offset points",
                    ha="center", va="bottom", color=TEXT2, fontsize=6.5, linespacing=1.0)
    ax.set_xscale("log", base=2)
    ax.set_xticks(px)
    ax.set_xticklabels([f"{p:g}" for p in px])
    ax.set_xlim(px[0] / 1.9, px[-1] * 1.05)
    ax.set_ylim(0, 3.7)
    ax.set_xlabel("face edge length [px]")
    ax.set_ylabel(r"best $\kappa$")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.2)
    fig.subplots_adjust(right=0.74)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "fig_footprint.pdf"))
    fig.savefig(os.path.join(OUT, "fig_footprint.png"), dpi=200)
    print("saved fig_footprint")




def sweep_table():
    """LaTeX rows for Table II: CD and PSNR per kappa at three pixel densities (seed 0), best per column in bold."""
    import glob
    runs = {}
    for f in glob.glob(os.path.join(BA, "results", "runs", "sweep_closed_*", "result.json")):
        r = json.load(open(f))
        c = r["config"]
        runs[(round(r["kappa_effective"], 2), c["ico_level"], c["resize_ratio"], c["seed"])] = r
    settings = [(6, 0.5), (6, 1.0), (5, 1.0)]               # 0.7, 2.7, 10.8 px^2 per face
    metrics = [("chamfer", min, lambda v: f"{1e4 * v:.2f}"), ("psnr", max, lambda v: f"{v:.2f}")]
    kappas = sorted({k[0] for k in runs if k[3] == 0})
    best = {}
    for key, pick, _ in metrics:
        for st in settings:
            vals = [(runs[(k, *st, 0)][key], k) for k in kappas if (k, *st, 0) in runs]
            best[(key, st)] = pick(vals)[1]
    lines = []
    for k in kappas:
        cells = [r"$\kgmr$" if abs(k - KGMR) < 0.01 else f"{k:g}"]
        for key, _, fmt in metrics:
            for st in settings:
                r = runs.get((k, *st, 0))
                if r is None:
                    cells.append("--")
                    continue
                v = fmt(r[key])
                cells.append(r"\textbf{" + v + "}" if best[(key, st)] == k else v)
        lines.append(" & ".join(cells) + r"\\")
    print("\n".join(lines))
    for k in sorted({k[0] for k in runs if k[3] > 0}):
        cds = [1e4 * runs[(k, 6, 1.0, s)]["chamfer"] for s in range(3) if (k, 6, 1.0, s) in runs]
        print(f"% seeds kappa={k}: CD " + ", ".join(f"{c:.2f}" for c in cds))
    return lines

if __name__ == "__main__":
    import sys
    if "table" in sys.argv:
        sweep_table()
    else:
        footprint_figure()
