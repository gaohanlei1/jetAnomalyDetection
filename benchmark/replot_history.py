"""Redraw loss.png of finished benchmark runs from their history.json.

New histories carry the true optimizer step / jets seen of every point. Older
ones (written before History tracked them) only have the points, so their
x-positions are reconstructed from each method's fixed schedule: the points of
a phase are spread uniformly over that phase's steps (exact up to the last,
possibly shorter, logging window).

Usage: python benchmark/replot_history.py runs/benchmark/qcd/cnn_ae/clean/seed0 [...]
       python benchmark/replot_history.py --task-root runs/benchmark/qcd
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

# method -> list of (phase name, batch, steps, number of logged points or None = from history)
SCHEDULES = {
    "anomalyclr": [("AnomalyCLR", 128, 78_125, None)],
    "jetclr": [("JetCLR", 128, 78_125, None)],
    "cnn_ae": [("CNN AE", 1024, 9_765, None)],
    "jbot": [("jBOT", 1024, 9_765, None)],
    "deep_svdd": [("AE pre-training", 200, 35_000, 350), ("Deep SVDD", 200, 15_000, 150)],
    "nae": [("AE pre-training", 128, 66_964, math.ceil(66_964 / 500)), ("NAE", 128, 11_160, 20)],
}
TITLES = {"anomalyclr": "AnomalyCLR-jets", "jetclr": "JetCLR (official recipe)",
          "cnn_ae": "CNN autoencoder (Farina et al.)", "jbot": "jBOT",
          "deep_svdd": "Deep SVDD (one-class)", "nae": "Normalized autoencoder (Dillon et al.)"}


def reconstruct(h: dict, method: str) -> dict:
    n_tr = len(next(iter(h["train"].values())))
    n_va = len(next(iter(h["val"].values())))
    if method.startswith("iad_part"):
        total = 500 * n_tr          # train flushed every 500 steps
        phases = [("IAD ParT", 512, total, None)]
    else:
        phases = SCHEDULES[method]
    ts, tj, vs, vj, stages = [], [], [], [], []
    step0 = jets0 = 0
    for i, (name, bs, steps, n) in enumerate(phases):
        last = i == len(phases) - 1
        nt = (n_tr - len(ts)) if (n is None or last) else n
        nv = (n_va - len(vs)) if (n is None or last) else n
        stages.append({"name": name, "step": step0, "jets": jets0, "batch_size": bs})
        for k in range(1, nt + 1):
            s = round(steps * k / nt)
            ts.append(step0 + s); tj.append(jets0 + s * bs)
        for k in range(1, nv + 1):
            s = round(steps * k / nv)
            vs.append(step0 + s); vj.append(jets0 + s * bs)
        step0 += steps; jets0 += steps * bs
    return dict(h, train_steps=ts, train_jets=tj, val_steps=vs, val_jets=vj, stages=stages)


def replot(run: Path) -> str:
    h = json.loads((run / "history.json").read_text())
    rel = run.parts
    method = next(p for p in rel if p in SCHEDULES or p.startswith("iad_part"))
    if not h.get("train_steps"):
        h = reconstruct(h, method)
    title = TITLES.get(method, method)
    if method.startswith("iad_part"):
        title = f"IAD ParT ({method.split('_')[-1]}) {rel[-3]} {rel[-2]}"
    C.plot_history(h, run / "loss.png", title)
    return method


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*", type=Path)
    p.add_argument("--task-root", type=Path, action="append", default=[],
                   help="runs/benchmark/<task>; replots every finished run below it.")
    a = p.parse_args()
    runs = list(a.runs)
    for root in a.task_root:   # bounded: <task>/<method>/<variant>[/<eps>]/seedN
        runs += [q.parent for pat in ("*/*/seed*/history.json", "*/*/*/seed*/history.json")
                 for q in root.glob(pat)]
    for r in runs:
        try:
            print(f"{replot(r):12s} {r}")
        except Exception as exc:
            print(f"[skip] {r}: {exc}")


if __name__ == "__main__":
    main()
