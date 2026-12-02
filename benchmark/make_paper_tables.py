"""LaTeX results tables (QCD, SM4, LOCO) for paper/main.tex from the aggregated CSVs.

    python benchmark/run_benchmark.py --aggregate --out runs/benchmark
    python benchmark/make_paper_tables.py --out runs/benchmark > runs/benchmark/paper_tables.tex

Every cell is "AUC (%) / max SIC". Scores are the pre-declared ones of
plot_results.py (UNSUP / CWOLA / IAD); no score is picked on the test set.
Weakly supervised rows are shown at the signal fractions in --eps (full scan:
the figures). Bold = best, underline = second best, for AUC and SIC separately within
each block. Tables are printed in paper order: SM4, LOCO, QCD.
"Mean" = mean over the signal columns. Runs whose seed is not "seed0"
(e.g. the superseded CNN AE "old_earlystop" run) are excluded.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SIGS = ["Hbb", "Hcc", "Hgg", "H4q", "Hqql", "Zqq", "Wqq", "Tbqq", "Tbl"]
LOCO = ["QCD"] + SIGS
TEX = {"QCD": r"QCD", "Hbb": r"$H{\to}b\bar b$", "Hcc": r"$H{\to}c\bar c$", "Hgg": r"$H{\to}gg$",
       "H4q": r"$H{\to}4q$", "Hqql": r"$H{\to}\ell\nu qq'$", "Zqq": r"$Z{\to}q\bar q$",
       "Wqq": r"$W{\to}qq'$", "Tbqq": r"$t{\to}bqq'$", "Tbl": r"$t{\to}b\ell\nu$"}

UNSUP = [  # row label, method, pre-declared score
    ("CNN AE", "cnn_ae", "mse"),
    ("NAE", "nae", "energy"),
    ("Deep SVDD", "deep_svdd", "svdd_dist"),
    ("HL $k$NN", "hl", "hl_knn30"),
    ("JetCLR", "jetclr", "knn30_l2"),
    ("AnomalyCLR", "anomalyclr", "rep_ae_mse"),
    ("jBOT", "jbot", "knn30_l2"),
    (r"\method{} (ours)", "lejepa", "cls_knn30"),
]
WEAK = [  # row label, kind, method, CWoLa representation
    ("IAD-ParT", "iad", "iad_part_weak", None),
    ("HL BDT", "cwola", "hl_bdt", "rep"),
    ("JetCLR + probe", "cwola", "jetclr", "rep"),
    ("AnomalyCLR + probe", "cwola", "anomalyclr", "rep"),
    ("jBOT + probe", "cwola", "jbot", "rep"),
    (r"\method{} + probe (ours)", "cwola", "lejepa", "cls"),
]
EPS_TEX = {"1e-2": r"10^{-2}", "3e-3": r"3\times10^{-3}", "1e-3": r"10^{-3}",
           "3e-4": r"3\times10^{-4}", "1e-4": r"10^{-4}"}


def unsup_value(un, task, sig, m, score, met):
    r = un[(un.task == task) & (un.signal == sig) & (un.method == m) & (un.score == score)]
    return r[met].mean() if len(r) else np.nan


def weak_value(un, cw, task, sig, kind, m, rep, eps, met):
    if kind == "iad":   # one IAD run per (signal, eps); it is scored on its own signal
        r = un[(un.task == task) & (un.method == m) & (un.variant == f"{sig}/eps{eps}") & (un.signal == sig)]
    else:
        r = cw[(cw.task == task) & (cw.signal == sig) & (cw.method == m) & (cw.representation == rep)
               & np.isclose(cw.signal_fraction, float(eps))]
    return r[met].mean() if len(r) else np.nan


def block(rows, cols):
    """rows: [(label, {col: (auc, sic)})] -> list of LaTeX lines; per column, best in bold and
    second best (next distinct value at the printed precision) underlined. SIC is only marked above 1.0."""
    def top2(vals):
        u = sorted({round(x, 1) for x in vals if np.isfinite(x)}, reverse=True)
        return (u + [None, None])[:2]
    rank = {}
    for c in cols + ["mean"]:
        rank[c] = (top2([100 * r[1][c][0] for r in rows]), top2([r[1][c][1] for r in rows]))

    def mark(txt, val, best2, floor=None):
        if len(rows) < 2 or (floor is not None and val <= floor):
            return txt
        if val == best2[0]:
            return rf"\textbf{{{txt}}}"
        if val == best2[1]:
            return rf"\underline{{{txt}}}"
        return txt
    out = []
    for label, v in rows:
        cells = []
        for c in cols + ["mean"]:
            a, s = v[c]
            if not np.isfinite(a):
                cells.append("--")
                continue
            ta, ts = f"{100 * a:.1f}", (f"{s:.1f}" if s < 99.95 else f"{s:.0f}")
            ta = mark(ta, round(100 * a, 1), rank[c][0])
            if np.isfinite(s):
                ts = mark(ts, round(s, 1), rank[c][1], floor=1.0)
            cells.append(f"{ta}\\,/\\,{ts}")
        out.append(f"    {label} & " + " & ".join(cells) + r" \\")
    return out


def with_mean(vals, cols):
    vals["mean"] = (np.mean([vals[c][0] for c in cols]), np.mean([vals[c][1] for c in cols]))
    return vals


def table(un, cw, task_of, cols, header, eps_list, caption, label, size, sep="2.2pt"):
    """task_of(col) -> (task, signal) of that column."""
    n = len(cols) + 1
    lines = [r"\begin{table}[tbp]", f"  \\caption{{{caption}}}", f"  \\label{{{label}}}",
             r"  \centering", f"  \\{size}", f"  \\setlength{{\\tabcolsep}}{{{sep}}}",
             r"  \begin{tabular}{l" + "c" * n + "}", r"    \toprule",
             "    Method & " + " & ".join(header) + r" & Mean \\", r"    \midrule",
             f"    \\multicolumn{{{n + 1}}}{{l}}{{\\emph{{Signal-agnostic (independent of $\\eps$)}}}} \\\\"]
    rows = []
    for lab, m, score in UNSUP:
        v = {c: tuple(unsup_value(un, *task_of(c), m, score, met) for met in ("auc", "sic_max")) for c in cols}
        rows.append((lab, with_mean(v, cols)))
    lines += block(rows, cols)
    for eps in eps_list:
        lines += [r"    \midrule",
                  f"    \\multicolumn{{{n + 1}}}{{l}}{{\\emph{{Weakly supervised, $\\eps={EPS_TEX[eps]}$}}}} \\\\"]
        rows = []
        for lab, kind, m, rep in WEAK:
            v = {c: tuple(weak_value(un, cw, *task_of(c), kind, m, rep, eps, met) for met in ("auc", "sic_max"))
                 for c in cols}
            rows.append((lab, with_mean(v, cols)))
        lines += block(rows, cols)
    lines += [r"    \midrule", f"    \\multicolumn{{{n + 1}}}{{l}}{{\\emph{{Signal-aware references}}}} \\\\"]
    ref = []
    v = {c: tuple(weak_value(un, cw, *task_of(c), "iad", "iad_part_truth", None, "1e-2", met)
                  for met in ("auc", "sic_max")) for c in cols}
    ref.append((r"IAD-ParT, true labels$^\dagger$", with_mean(v, cols)))
    v = {c: tuple(unsup_value(un, *task_of(c), "supervised", f"sup_{task_of(c)[1]}", met)
                  for met in ("auc", "sic_max")) for c in cols}
    ref.append((r"Supervised ParT$^\ddagger$", with_mean(v, cols)))
    for r in ref:
        lines += block([r], cols)
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    p.add_argument("--eps", default="1e-2,1e-3")
    a = p.parse_args()
    un = pd.read_csv(a.out / "unsupervised_metrics.csv").replace([np.inf, -np.inf], np.nan)
    cw = pd.read_csv(a.out / "cwola_metrics.csv").replace([np.inf, -np.inf], np.nan)
    un = un[un.seed.astype(str) == "seed0"]
    cw["representation"] = cw.get("representation", "rep")
    cw["representation"] = cw["representation"].fillna("rep")
    eps = a.eps.split(",")
    common = (r"Each cell is AUC (\%) / maximum SIC $\epsilon_S/\sqrt{\epsilon_B}$ "
              r"($\epsilon_B\geq10^{-4}$, so SIC $\leq 100$). Signal-agnostic methods use their "
              r"pre-declared score (Sec.~\ref{sec:protocol}); weakly supervised methods are shown at two "
              r"signal fractions (full scan in Fig.~\ref{FIG}). Bold: best; underline: second best; AUC "
              r"and SIC ranked separately within each block (SIC values $\leq1.0$ not marked). $^\dagger$IAD-ParT trained with the true labels of the same jets at "
              r"$\eps=10^{-2}$. $^\ddagger$Official JetClass-pretrained ParT classifier (labelled-signal ceiling).")

    sm4_sigs = [s for s in SIGS if s in set(un[un.task == "sm4"].signal)]
    print(table(un, cw, lambda c: ("sm4", c), sm4_sigs, [TEX[s] for s in sm4_sigs], eps,
                r"Anomaly detection on the SM4 task (background: QCD, $W$, $Z$, $t\to bqq'$; signal: each "
                r"of the six other classes). " + common.replace("FIG", "fig:eps-scan-sm4"), "tab:sm4", "scriptsize"))
    print()
    loco = [c for c in LOCO if f"loco_{c}" in set(un.task)]
    print(table(un, cw, lambda c: (f"loco_{c}", c), loco, [TEX[c] for c in loco], eps,
                r"Leave-one-class-out (LOCO): the column names the held-out class, which is the signal; "
                r"the other nine classes form the background. " + common.replace("FIG", "fig:eps-scan-loco"), "tab:loco", "tiny"))
    print()
    qcd_sigs = [s for s in SIGS if s in set(un[un.task == "qcd"].signal)]
    print(table(un, cw, lambda c: ("qcd", c), qcd_sigs, [TEX[s] for s in qcd_sigs], eps,
                r"Anomaly detection on the QCD-background task (background: QCD; signal: each of the nine "
                r"other JetClass classes). " + common.replace("FIG", "fig:eps-scan"), "tab:qcd", "scriptsize", sep="1.7pt"))


if __name__ == "__main__":
    main()
