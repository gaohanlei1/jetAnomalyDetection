"""Paper figure: performance vs signal fraction, per task and signal (PNG).

Solid lines with markers = weakly supervised methods (value at each eps; with
several seeds: mean, bars = min..max over seeds; a single run has no bar).
Dashed horizontal lines   = signal-fraction-independent unsupervised scores.
Dotted dark line          = official pretrained supervised ParT (labelled-signal ceiling).
Star                      = IAD ParT trained on the same events with their true
                            labels, at eps = 1e-2 only (supervised at that budget).

Every legend entry has its own fixed colour in every figure. LeJEPA is the only
saturated colour (blues, bold); each baseline has one muted hue -- deep tone for its
unsupervised line, pale tint for its weakly supervised curve, thin lines. All of it is
set in the STYLE dict at the top of this file. Unsupervised scores are PRE-DECLARED
per method (no picking the best score on the test set): k = 30 follows jBOT's
default. LeJEPA is shown on its pre-projector backbone embedding ("LeJEPA") and
on its representation-head output ("LeJEPA proj."). SIC and background rejection
use a log y-axis; the small arrow in each panel marks the better direction.

    python benchmark/run_benchmark.py --aggregate --out runs/benchmark
    python benchmark/plot_results.py --out runs/benchmark --metric auc
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np
import pandas as pd

# =====================================================================================
#  STYLE  --  edit colours / line styles / markers / widths of every method HERE.
#  One entry per legend item; the legend order is the order of this dict.
#    color : any matplotlib colour (hex)
#    ls    : "-" solid curve | DASH | DASHDOT | DOT  (or any matplotlib dash tuple)
#    marker: matplotlib marker ("o", "s", "D", "^", "v", "P", "*", ...) or None for no marker
#    lw    : line width;  ms: marker size;  z: drawing order (higher = on top)
#  Palette (quiet, sea-like): LeJEPA owns the saturated blues (colorhunt "sea" 3282B8 /
#  005A9C ...); each baseline method has ONE muted hue: a deep tone for its unsupervised
#  dashed line, a pale tint for its weakly supervised curve (JetCLR slate-indigo, jBOT moss,
#  AnomalyCLR teal, HL ochre, IAD peach; NAE plum, CNN AE clay, Deep SVDD grey).
# =====================================================================================
DASH, DASHDOT, DOT = (0, (4.5, 2.5)), (0, (6, 2, 1.5, 2)), (0, (1, 1.6))
STYLE = {
    # ---- LeJEPA (ours): the only saturated colour -- the "sea" blues; bold ----
    "LeJEPA + linear CWoLa":       dict(color="#3282B8", ls="-",  marker="o",  lw=2.4, ms=6.0, z=5, mew=0.9),
    "LeJEPA proj. + linear CWoLa": dict(color="#8EC3E6", ls="-",  marker="o",  lw=2.4, ms=6.0, z=4, mew=0.9),
    "LeJEPA kNN30":                dict(color="#005A9C", ls=DASH, marker=None, lw=2.4, z=4),
    "LeJEPA proj. kNN30":          dict(color="#60A5D6", ls=DASH, marker=None, lw=2.4, z=4),
    # ---- weakly supervised baselines: pale ("虚") tints, thin, small markers ----
    "JetCLR + linear CWoLa":       dict(color="#A6A3D6", ls="-",  marker="s",  lw=0.8, ms=3.5, z=3, mew=0.2),
    "jBOT + linear CWoLa":         dict(color="#B4C48A", ls="-",  marker="v",  lw=0.8, ms=3.5, z=3, mew=0.2),
    "AnomalyCLR + linear CWoLa":   dict(color="#8ED1B4", ls="-",  marker="P",  lw=0.8, ms=3.5, z=3, mew=0.2),
    "HL BDT":                      dict(color="#D9C68F", ls="-",  marker="^",  lw=0.8, ms=3.5, z=3, mew=0.2),
    "IAD ParT":                    dict(color="#F0A58C", ls="-",  marker="D",  lw=0.8, ms=3.2, z=3, mew=0.2),
    "IAD ParT, true labels":       dict(color="#D9825E", ls="none", marker="*", lw=0,  ms=9,   z=3, mew=0.2),
    # ---- unsupervised baselines: deeper ("实") but desaturated tones of the same hues, thin ----
    "JetCLR":                      dict(color="#A6A3D6", ls=DOT, marker=None, lw=2.0, z=2),
    "jBOT":                        dict(color="#B4C48A", ls=DOT, marker=None, lw=2.0, z=2),
    "AnomalyCLR":                  dict(color="#8ED1B4", ls=DOT, marker=None, lw=2.0, z=2),
    "HL kNN":                      dict(color="#D9C68F", ls=DOT, marker=None, lw=2.0, z=2),
    "NAE":                         dict(color="#7D5A87", ls=DOT, marker=None, lw=2.0, z=2),
    "CNN AE":                      dict(color="#9A6650", ls=DOT, marker=None, lw=2.0, z=2),
    "Deep SVDD":                   dict(color="#8D939A", ls=DOT, marker=None, lw=2.0, z=2),
    # ---- ceiling: quiet grey ----
    "Pretrained Sup. ParT":        dict(color="#9AA0A6", ls=DASHDOT,  marker=None, lw=1.2, z=1),
}
# Axes / text colours (not data):
INK, INK_SOFT, GRID, FAINT = "#2B2B2B", "#5A5A5A", "#ECECEC", "#C4C4C4"
# =====================================================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK_SOFT, "axes.labelcolor": INK, "axes.linewidth": 0.8,
    "xtick.color": INK_SOFT, "ytick.color": INK_SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "axes.grid.which": "major", "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.facecolor": "white",
})

# Which numbers each legend entry shows (data selection only; styling is in STYLE above).
CWOLA = [  # legend name, method, CWoLa representation ("cls" = LeJEPA backbone embedding)
    ("LeJEPA + linear CWoLa", "lejepa", "cls"),
    ("LeJEPA proj. + linear CWoLa", "lejepa", "rep"),
    ("JetCLR + linear CWoLa", "jetclr", "rep"),
    ("jBOT + linear CWoLa", "jbot", "rep"),
    ("AnomalyCLR + linear CWoLa", "anomalyclr", "rep"),
    ("HL BDT", "hl_bdt", "rep"),
]
IAD = [("IAD ParT", "weak"), ("IAD ParT, true labels", "truth")]
UNSUP = [  # legend name, method, pre-declared score
    ("LeJEPA kNN30", "lejepa", "cls_knn30"),
    ("LeJEPA proj. kNN30", "lejepa", "knn30"),
    ("JetCLR", "jetclr", "knn30_l2"),
    ("jBOT", "jbot", "knn30_l2"),
    ("AnomalyCLR", "anomalyclr", "rep_ae_mse"),
    ("HL kNN", "hl", "hl_knn30"),
    ("NAE", "nae", "energy"),
    ("CNN AE", "cnn_ae", "mse"),
    ("Deep SVDD", "deep_svdd", "svdd_dist"),
]
SUP = "Pretrained Sup. ParT"
ORDER = list(STYLE)   # legend order

METRIC_NAME = {"auc": "AUC", "sic_max": "Max SIC",
               "rej_at_effs30": "Background Rejection at 30% Signal Efficiency"}
AXIS_NAME = {"auc": "AUC", "sic_max": r"Max SIC  $\epsilon_S/\sqrt{\epsilon_B}$",
             "rej_at_effs30": r"Background rejection $1/\epsilon_B$ at $\epsilon_S=0.3$"}
LOG_Y = {"sic_max", "rej_at_effs30"}
HIGHER_IS_BETTER = {"auc": True, "sic_max": True, "rej_at_effs30": True}


# JetClass class order (panel order of the LOCO figure)
CLASS_ORDER = ["label_QCD", "label_Hbb", "label_Hcc", "label_Hgg", "label_H4q", "label_Hqql",
               "label_Zqq", "label_Wqq", "label_Tbqq", "label_Tbl"]


def task_title(task: str) -> str:
    if task == "qcd":
        return "QCD Background"
    if task == "sm4":
        return "SM4 Background (QCD, W, Z, t)"
    if task.startswith("loco_"):
        return f"LOCO {task.removeprefix('loco_')}"
    return task


def finite(v):
    v = np.asarray(v, dtype=float)
    return v[np.isfinite(v) & (v > 0)]


def better_arrow(ax, higher: bool) -> None:
    """Small faint arrow just above the top of the y-axis (outside the plot area):
    the better direction of the y-axis."""
    y0, y1 = (0.915, 1.015)
    if not higher:
        y0, y1 = y1, y0
    # a fixed 34 pt left of the y-axis: clear of the tick labels (up to "1000") in every panel size
    from matplotlib.transforms import offset_copy
    tr = offset_copy(ax.transAxes, fig=ax.figure, x=-34, y=0, units="points")
    arrow = ax.annotate("", xy=(0, y1), xytext=(0, y0), xycoords=tr, annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>,head_width=0.16,head_length=0.3",
                                color=FAINT, lw=1.0, shrinkA=0, shrinkB=0))
    arrow.set_in_layout(True)   # constrained layout reserves room for it (left-column panels)


def draw_panel(ax, task, sig, met, clean, cw, handles, title=None):
    """One panel: every method's ``met`` vs signal fraction for ``task`` / signal ``sig``.
    Fills ``handles`` (legend label -> artist)."""
    d = clean[(clean.task == task) & (clean.signal == sig)]
    vals = []

    def hline(v, label):
        st = STYLE[label]
        handles[label] = ax.axhline(v, color=st["color"], ls=st["ls"], lw=st["lw"],
                                    label=label, zorder=st["z"])
        vals.append(v)

    def curve(g, label):
        # mean over runs; bars = min..max over runs (no std below zero on a log axis)
        st = STYLE[label]
        y, lo, hi = g.mean(), g.min(), g.max()
        ls = st["ls"] if len(y) > 1 else "none"   # a single point (true-label star): no line
        kw = dict(color=st["color"], marker=st["marker"], ms=st.get("ms", 4.5), lw=st["lw"],
                  ls=ls, label=label, zorder=st["z"], markeredgewidth=st.get("mew", 0),
                  markeredgecolor="white")
        if g.count().max() > 1:   # bars only when a point averages several runs (seeds)
            e = np.vstack([(y - lo).values, (hi - y).values])
            handles[label] = ax.errorbar(y.index, y.values, yerr=e, capsize=2, elinewidth=1, **kw)
        else:
            handles[label], = ax.plot(y.index, y.values, **kw)
        vals.extend(list(y.values))

    sup = d[(d.method == "supervised") & (d.score == f"sup_{sig}")]
    sup_v = sup[met].mean() if len(sup) else None
    if sup_v is not None:
        st = STYLE[SUP]
        handles[SUP] = ax.axhline(sup_v, color=st["color"], ls=st["ls"], lw=st["lw"], label=SUP,
                                  zorder=st["z"])
        if met not in LOG_Y:
            vals.append(sup_v)
    for label, m, score in UNSUP:
        r = d[(d.method == m) & (d.score == score)]
        if len(r):
            hline(r[met].mean(), label)
    for label, mode in IAD:
        # each IAD run is trained for ONE injected signal (variant "<sig>/eps..") but its
        # test_metrics.json scores every signal: keep only the runs trained for this one
        r = d[(d.method == f"iad_part_{mode}") & (d.score == f"iad_part_{mode}")
              & d["variant"].astype(str).str.startswith(f"{sig}/")]
        if len(r):
            eps = r["variant"].str.extract(r"eps([0-9.e+-]+)")[0].astype(float)
            g = r.assign(eps=eps).groupby("eps")[met]
            curve(g, label)
    c = cw[(cw.task == task) & (cw.signal == sig)]
    for label, m, rep in CWOLA:
        r = c[(c.method == m) & (c.representation == rep)]
        if len(r):
            curve(r.groupby("signal_fraction")[met], label)
    ax.set_xscale("log")
    if title:
        ax.set_title(title, color=INK, pad=4)
    ax.set_xlabel("Signal fraction  S/(S+B)")
    ax.set_ylabel(AXIS_NAME[met])
    v = finite(vals)
    if met in LOG_Y:
        ax.set_yscale("log")
        if len(v):
            top = v.max() * 1.6
            ax.set_ylim(max(v.min(), 1e-3) / 1.3, top)
            # the supervised ceiling is often orders of magnitude higher: keep the
            # axis on the compared methods and print the ceiling instead
            if sup_v is not None and np.isfinite(sup_v) and sup_v > top:
                ax.text(0.015, 0.975, f"{SUP}: {sup_v:,.0f} (off scale)",
                        transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK_SOFT)
            elif sup_v is not None and np.isfinite(sup_v):
                ax.set_ylim(top=max(top, sup_v * 1.3))
        lo_, hi_ = ax.get_ylim()
        decades = np.log10(hi_ / lo_)
        subs = (1.0,) if decades > 2.2 else (1.0, 3.0) if decades > 1.2 else (1.0, 2.0, 5.0)
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if met == "sic_max":
            ax.axhline(1.0, color=FAINT, lw=0.9, zorder=1)
    else:
        ax.axhline(0.5, color=FAINT, lw=0.9, zorder=1)
        if len(v):
            ax.set_ylim(min(v.min(), 0.5) - 0.03, min(1.0, v.max()) + 0.03)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    better_arrow(ax, HIGHER_IS_BETTER[met])


def save_legend(fig, handles, **kw):
    labels = [l for l in ORDER if l in handles]
    return fig.legend([handles[l] for l in labels], labels, handlelength=2.8, **kw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    p.add_argument("--metric", default="auc", choices=list(METRIC_NAME))
    a = p.parse_args()
    met = a.metric
    # 1/eps_B = inf (no test background left at that eps_S) cannot be drawn: treated as missing
    un = pd.read_csv(a.out / "unsupervised_metrics.csv").replace([np.inf, -np.inf], np.nan)
    cw_path = a.out / "cwola_metrics.csv"
    cw = pd.read_csv(cw_path) if cw_path.exists() else pd.DataFrame(columns=["task", "signal", "method"])
    cw = cw.replace([np.inf, -np.inf], np.nan)
    if "representation" not in cw:
        cw["representation"] = "rep"
    cw["representation"] = cw["representation"].fillna("rep")
    figdir = a.out / "figures"
    figdir.mkdir(exist_ok=True)
    clean = un[un["variant"].astype(str).str.startswith("clean") | un["method"].str.startswith("iad_part")]
    tasks = list(un["task"].unique())

    # ---- qcd / sm4: one panel per signal, 3 per row, legend below ----
    for task in sorted(t for t in tasks if not t.startswith("loco_")):
        sigs = sorted(s for s in un[un.task == task]["signal"].unique() if s != "all_signals")
        n = len(sigs)
        cols = min(3, n)
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.3 * rows + 1.0), squeeze=False,
                                 layout="constrained")
        handles = {}
        for ax, sig in zip(axes.flat, sigs):
            draw_panel(ax, task, sig, met, clean, cw, handles, title=sig)
        for ax in list(axes.flat)[n:]:
            ax.axis("off")
        fig.suptitle(f"{task_title(task)} - {METRIC_NAME[met]} at Different Signal Fractions",
                     fontsize=11.5, color=INK)
        save_legend(fig, handles, loc="outside lower center", ncol=5, fontsize=7.5,
                    columnspacing=1.6, labelspacing=0.5)
        path = figdir / f"{task}_{met}_vs_fraction.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")

    # ---- LOCO: the 10 tasks in one figure (4 x 3; legend in the two free slots of row 4) ----
    loco = [f"loco_{c.removeprefix('label_')}" for c in CLASS_ORDER if f"loco_{c.removeprefix('label_')}" in tasks]
    if loco:
        fig = plt.figure(figsize=(4.6 * 3, 3.3 * 4 + 0.4), layout="constrained")
        gs = fig.add_gridspec(4, 3)
        handles = {}
        for i, task in enumerate(loco):
            ax = fig.add_subplot(gs[i // 3, i % 3])
            sig = task.removeprefix("loco_")   # the held-out class is the signal
            draw_panel(ax, task, sig, met, clean, cw, handles, title=f"LOCO {sig}")
        lax = fig.add_subplot(gs[len(loco) // 3, len(loco) % 3:]) if len(loco) % 3 else \
            fig.add_subplot(gs[3, :])
        lax.axis("off")
        labels = [l for l in ORDER if l in handles]
        lax.legend([handles[l] for l in labels], labels, loc="center", ncol=2, fontsize=8,
                   handlelength=2.8, columnspacing=2.0, labelspacing=0.6, frameon=False)
        fig.suptitle(f"Leave-One-Class-Out (LOCO) - {METRIC_NAME[met]} at Different Signal Fractions",
                     fontsize=11.5, color=INK)
        path = figdir / f"loco_{met}_vs_fraction.png"
        fig.savefig(path)
        plt.close(fig)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
