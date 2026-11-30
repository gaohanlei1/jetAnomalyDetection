"""One-click launcher for the JetClass anomaly-detection benchmark.

It only orchestrates: every method has its own training/evaluation script in
benchmark/ (training loops live there). The launcher expands
tasks x methods x (contamination) x seeds into jobs, skips jobs whose result
file already exists, and either prints, runs locally (inside an allocated GPU
session) or writes one sbatch script per job.

Examples
--------
# show what would run for the QCD task
python benchmark/run_benchmark.py --tasks qcd --mode print

# run everything for sm4 sequentially inside an interactive GPU session
python benchmark/run_benchmark.py --tasks sm4 --mode local

# write sbatch scripts (inspect them, then submit with the printed command)
python benchmark/run_benchmark.py --tasks qcd,sm4,loco --mode sbatch

# quick end-to-end smoke test (tiny data / steps)
python benchmark/run_benchmark.py --tasks qcd --smoke --mode local --out runs/benchmark_smoke

# collect all finished results: CSV tables, job-completion report, result
# figures (AUC / max SIC / rejection) and every run's loss.png
python benchmark/run_benchmark.py --aggregate --out runs/benchmark
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from benchmark.common import SHORT, all_task_names, get_task  # noqa: E402

PY = "python -u"
ALL_METHODS = ["supervised", "hl", "hl_bdt", "cnn_ae", "nae", "deep_svdd", "jetclr", "anomalyclr",
               "jbot", "lejepa", "iad_part"]
# Unsupervised / representation methods that accept --contamination-*.
CONTAMINABLE = {"hl", "cnn_ae", "nae", "deep_svdd", "jetclr", "anomalyclr", "jbot", "lejepa"}
REPRESENTATION = {"jetclr", "anomalyclr", "jbot", "lejepa"}
# LeJEPA: 2 global + 6 local + 4 negative views of a 128-jet batch -> Blackwell
# (RTX PRO 6000 96 GB / B200) for memory and speed.
METHOD_CONSTRAINT = {"lejepa": "blackwell"}
# CPU-only methods (no GPU requested): the HL BDT is sklearn HGB; its 50-model
# ensemble is fitted in parallel (models/hl_features.HGBEnsemble, 16 cores =
# 4 workers x 4 OpenMP threads; batch QOS caps a user at 64 CPUs -> 4 jobs at once).
CPU_METHODS = {"hl_bdt": {"partition": "batch", "cpus": 16, "hours": 24}}
WALLTIME_H = {"supervised": 2, "hl": 6, "hl_bdt": 48, "cnn_ae": 8, "nae": 36, "deep_svdd": 12,
              "jetclr": 48, "anomalyclr": 36, "jbot": 24, "lejepa": 24, "iad_part": 24}

# LeJEPA semi-sup-triplet defaults = plots/jetclass runs (train_jetclass_singlegpu-32.sh).
# Backbone = official ParT size (JetClass_full: embed 128, node-embedding MLP
# 128-512-128, 8 heads, 8 particle-attention layers, 2 class-attention layers,
# FFN x4, pair-embedding MLP width 64, dropout 0.1). Objective / augmentation /
# optimiser settings from train_jetclass_singlegpu-32.sh. Length: one pass over
# the common 10M pool = 78,125 steps x 128 (25 x 3125); warm-up = 10% of steps.
LEJEPA_ARGS = [
    "--model", "semi-sup-triplet", "--embed-dim", "128", "--representation-dim", "128",
    "--dropout", "0.1", "--num-layers", "8", "--num-heads", "8", "--ffn-mult", "4",
    "--batch-size", "128",
    "--steps-per-epoch", "3125", "--val-steps", "100", "--eval-steps", "100", "--epochs", "25",
    "--warmup-steps", "7813",
    "--learning-rate", "1e-3", "--weight-decay", "5e-2", "--precision", "bf16",
    "--num-global-views", "2", "--num-local-views", "6", "--num-negative-views", "4",
    "--batch-mix-prob", "0.4", "--pt-resample-prob", "0.25", "--node-deta-dphi-rotation-prob", "0.1",
    "--deta-dphi-shuffle-prob", "0.1", "--identity-shuffle-prob", "0.15",
    "--global-drop-pt-frac-min", "0.0", "--global-drop-pt-frac-max", "0.3",
    "--local-drop-pt-frac-min", "0.3", "--local-drop-pt-frac-max", "0.75",
    "--batch-mix-anchor-frac-min", "0.4", "--batch-mix-anchor-frac-max", "0.6",
    "--anomaly-score", "mahalanobis", "--pairwise-hidden-dim", "64",
    "--triplet-weight", "0.1", "--triplet-margin", "0.2",
    "--num-workers", "4", "--prefetch-factor", "2", "--shuffle-active-shards", "3",
    "--compile",
]


@dataclass
class Job:
    name: str
    method: str
    out_dir: Path
    commands: List[List[str]]
    done_file: Path
    hours: int

    def shell(self) -> str:
        return "\n".join(" ".join(shlex.quote(c) for c in cmd) for cmd in self.commands)


def expand_tasks(spec: str) -> List[str]:
    names: List[str] = []
    for t in spec.split(","):
        t = t.strip()
        if t == "loco":
            names += [n for n in all_task_names() if n.startswith("loco_")]
        elif t == "all":
            names += all_task_names()
        elif t:
            get_task(t)
            names.append(t)
    return list(dict.fromkeys(names))


def build_jobs(a) -> List[Job]:
    out = Path(a.out).resolve()
    methods = [m for m in a.methods.split(",") if m]
    unknown = sorted(set(methods) - set(ALL_METHODS))
    if unknown:
        raise SystemExit(f"Unknown methods {unknown}; choose from {ALL_METHODS}")
    seeds = [int(s) for s in a.seeds.split(",") if s]
    fractions = [f for f in a.cwola_fractions.split(",") if f]
    cont_fracs = [float(f) for f in a.contamination_fractions.split(",") if f]
    common = ["--data-root", a.data_root, "--num-workers", str(a.num_workers)]
    if a.smoke:
        common += ["--n-train", "8000", "--train-jets", "8000", "--n-val", "2000",
                   "--n-test-per-class", "2000", "--bank-size", "2000", "--max-steps", "30",
                   "--probe-n-mixture", "2000"]
    jobs: List[Job] = []
    for task_name in expand_tasks(a.tasks):
        task = get_task(task_name)
        for method in methods:
            # contamination settings: (label, eps); (None, 0) = clean training
            settings = [(None, 0.0)]
            if method in CONTAMINABLE:
                for eps in cont_fracs:
                    if eps > 0:
                        labels = [l for l in (a.contamination_labels.split(",") if a.contamination_labels
                                              else [SHORT[s] for s in task.signals])]
                        settings += [(l, eps) for l in labels]
            for label, eps in settings:
                variant = "clean" if not eps else f"contam_{label}_eps{eps:g}"
                cflags = [] if not eps else ["--contamination-label", f"label_{label}",
                                             "--contamination-fraction", f"{eps:g}"]
                for seed in seeds:
                    jobs += make_method_jobs(a, method, task_name, task, variant, cflags, seed,
                                             common, fractions, out, label, eps)
    return jobs


def make_method_jobs(a, method, task_name, task, variant, cflags, seed, common, fractions, out,
                     cont_label, cont_eps) -> List[Job]:
    base = out / task_name / method / variant / f"seed{seed}"
    std = ["--task", task_name, "--seed", str(seed), "--injection-seed", str(seed)] + common + cflags
    cw = ["--cwola-fractions", ",".join(fractions), "--cwola-seeds", str(seed)] if (
        fractions and variant == "clean") else []
    script = lambda s: [*PY.split(), str(REPO / "benchmark" / s)]
    jobs: List[Job] = []
    if method == "supervised":
        if variant == "clean" and seed == int(a.seeds.split(",")[0]):
            jobs.append(Job(f"{task_name}-supervised", method, base,
                            [script("eval_supervised_part.py") + std + ["--output-dir", str(base)]],
                            base / "test_metrics.json", WALLTIME_H[method]))
    elif method == "hl":
        jobs.append(Job(f"{task_name}-hl-{variant}-s{seed}", method, base,
                        [script("train_hl.py") + std + ["--output-dir", str(base)]],
                        base / "test_metrics.json", WALLTIME_H[method]))
    elif method == "hl_bdt":
        if variant == "clean" and fractions:
            for sig in task.signals:
                d = out / task_name / "hl_bdt" / SHORT[sig] / f"seed{seed}"
                jobs.append(Job(f"{task_name}-hl_bdt-{SHORT[sig]}-s{seed}", method, d,
                                [script("train_hl.py") + std + cw + ["--signals", SHORT[sig],
                                 "--skip-unsupervised", "--output-dir", str(d)]],
                                d / "cwola_metrics.json", WALLTIME_H[method]))
    elif method in {"cnn_ae", "nae", "deep_svdd", "jetclr", "anomalyclr", "jbot"}:
        s = {"cnn_ae": "train_cnn_ae.py", "nae": "train_nae.py", "deep_svdd": "train_deep_svdd.py",
             "jetclr": "train_jetclr.py", "anomalyclr": "train_anomalyclr.py", "jbot": "train_jbot.py"}[method]
        extra = cw if method in REPRESENTATION else []
        jobs.append(Job(f"{task_name}-{method}-{variant}-s{seed}", method, base,
                        [script(s) + std + extra + ["--output-dir", str(base)]],
                        base / "test_metrics.json", WALLTIME_H[method]))
    elif method == "lejepa":
        train_dir = base / "backbone"
        bkg = ",".join(task.backgrounds)
        cls_w = "0" if len(task.backgrounds) == 1 else str(a.lejepa_classification_weight)
        manifest = base / "train_manifest.json"
        manifest_args = (["--task", task_name, "--injection-seed", str(seed), "--data-root", a.data_root,
                          "--num-workers", str(a.num_workers)] + cflags
                         + (["--n-train", "8000"] if a.smoke else []))
        make_manifest = script("make_manifest.py") + manifest_args + ["--out", str(manifest)]
        train = [*PY.split(), str(REPO / "scripts" / "run_train_lejepa_part.py"), "--dataset", "jetclass",
                 "--train-manifest", str(manifest),
                 "--dataset-root", a.data_root, "--background-labels", bkg, "--signal-labels",
                 ",".join(task.signals), "--classification-weight", cls_w, "--seed", str(seed),
                 "--output-dir", str(train_dir)] + LEJEPA_ARGS + shlex.split(a.lejepa_extra)
        # contamination (if any) is already inside the manifest (same injected
        # events as every other method), so no LeJEPA contamination flags.
        if a.smoke:
            train += ["--steps-per-epoch", "20", "--epochs", "1", "--val-steps", "2", "--eval-steps", "2",
                      "--warmup-steps", "5", "--roc-eval-every", "0"]
        ev = script("eval_lejepa.py") + std + cw + ["--run-dir", str(train_dir), "--output-dir", str(base)]
        cmds = ([] if (train_dir / "best_model.pth").exists() else [make_manifest, train]) + [ev]
        jobs.append(Job(f"{task_name}-lejepa-{variant}-s{seed}", method, base, cmds,
                        base / "test_metrics.json", WALLTIME_H[method]))
    elif method == "iad_part":
        if variant != "clean":
            return jobs
        modes = ["weak"] + (["truth"] if a.iad_truth else [])
        for sig in task.signals:
            for f in fractions:
                for mode in modes:
                    if mode == "truth" and a.iad_truth_fractions != "all" and \
                            f not in a.iad_truth_fractions.split(","):
                        continue
                    d = out / task_name / f"iad_part_{mode}" / SHORT[sig] / f"eps{f}" / f"seed{seed}"
                    cmd = script("train_iad_part.py") + std + ["--signal", SHORT[sig], "--signal-fraction", f,
                                                               "--label-mode", mode, "--epochs",
                                                               str(a.iad_epochs), "--output-dir", str(d)]
                    jobs.append(Job(f"{task_name}-iad_{mode}-{SHORT[sig]}-{f}-s{seed}", method, d, [cmd],
                                    d / "test_metrics.json", WALLTIME_H[method]))
    return jobs


SBATCH_HEADER = """#!/bin/bash
#SBATCH --nodes=1
{resource_lines}#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH -t {hours}:00:00
#SBATCH --mem={mem}
#SBATCH --job-name='BENCH-{name}'
#SBATCH --output={log_dir}/%x.%j.out
#SBATCH --error={log_dir}/%x.%j.err
export PYTHONIOENCODING=utf-8
export PYTHONUNBUFFERED=1
module load miniforge3/25.3.0-3
source ${{MAMBA_ROOT_PREFIX}}/etc/profile.d/conda.sh
conda activate {conda_env}
cd {repo}
{gpu_info}set -e
"""


def write_sbatch(jobs: List[Job], a) -> Path:
    sdir = Path(a.out).resolve() / "sbatch"
    log_dir = Path(a.out).resolve() / "slurm_logs"
    sdir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for job in jobs:
        cpu = CPU_METHODS.get(job.method)
        hours = 1 if a.smoke else (cpu["hours"] if cpu else job.hours)
        if cpu:
            resources = f"#SBATCH -p {cpu['partition']}\n"
            cpus, gpu_info = cpu["cpus"], ""
        else:
            constraint = a.constraint or METHOD_CONSTRAINT.get(job.method, "")
            resources = (f"#SBATCH -p {a.partition} --gres=gpu:1\n#SBATCH -A {a.account}\n"
                         + (f"#SBATCH --constraint={constraint}\n" if constraint else ""))
            cpus, gpu_info = a.cpus, "nvidia-smi\n"
        text = SBATCH_HEADER.format(resource_lines=resources, cpus=cpus,
                                    hours=hours, mem=a.mem, name=job.name, log_dir=log_dir,
                                    conda_env=a.conda_env, repo=REPO, gpu_info=gpu_info)
        text += f"mkdir -p {shlex.quote(str(job.out_dir))}\n" + job.shell() + "\n"
        path = sdir / f"{job.name}.sh"
        path.write_text(text)
        paths.append(path)
    def write_submit(name, ps):
        f = sdir / name
        f.write_text("#!/bin/bash\n# Review the scripts in this directory before running.\n" +
                     "".join(f"sbatch {shlex.quote(str(p))}\n" for p in ps))
        return f
    submit = write_submit("submit_all.sh", paths)
    by_task: Dict[str, List[Path]] = {}
    for job, path in zip(jobs, paths):
        by_task.setdefault(job.name.split("-")[0], []).append(path)
    for t, ps in by_task.items():
        write_submit(f"submit_{t}.sh", ps)
    return submit


def run_local(jobs: List[Job], a) -> None:
    log = Path(a.out).resolve() / "local_logs"
    log.mkdir(parents=True, exist_ok=True)
    failed = []
    for i, job in enumerate(jobs, 1):
        job.out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{i}/{len(jobs)}] {job.name}", flush=True)
        t0 = time.time()
        with open(log / f"{job.name}.log", "w") as fh:
            for cmd in job.commands:
                print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
                r = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
                if r.returncode != 0:
                    failed.append(job.name)
                    print(f"    FAILED (exit {r.returncode}); see {log / (job.name + '.log')}")
                    break
        print(f"    {time.time() - t0:.0f}s", flush=True)
    print(f"\nFinished: {len(jobs) - len(failed)} ok, {len(failed)} failed {failed}")


def aggregate(a) -> None:
    import csv

    out = Path(a.out).resolve()
    rows, cw_rows = [], []
    for f in sorted(out.rglob("test_metrics.json")):
        rel = f.parent.relative_to(out).parts
        m = json.loads(f.read_text())
        for score, per_sig in m["metrics"].items():
            for sig, vals in per_sig.items():
                rows.append({"run": "/".join(rel), "task": m["task"]["name"], "method": rel[1],
                             "variant": "/".join(rel[2:-1]), "seed": rel[-1], "score": score,
                             "signal": sig, **vals})
    for f in sorted(out.rglob("cwola_metrics.json")):
        rel = f.parent.relative_to(out).parts
        m = json.loads(f.read_text())
        by_rep = {"rep": m["results"], **m.get("results_by_rep", {})}
        for rep, res in by_rep.items():
            for sig, per_f in res.items():
                for frac, entries in per_f.items():
                    for e in entries:
                        cw_rows.append({"run": "/".join(rel), "task": m["task"]["name"], "method": rel[1],
                                        "representation": rep, "signal": sig,
                                        "signal_fraction": float(frac), **e})
    for name, data in (("unsupervised_metrics.csv", rows), ("cwola_metrics.csv", cw_rows)):
        if not data:
            continue
        keys = list(dict.fromkeys(k for r in data for k in r))
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(data)
        print(f"wrote {out / name} ({len(data)} rows)")
    completion_report(out)
    if rows and not a.no_plots:
        here = Path(__file__).resolve().parent
        for metric in ("auc", "sic_max", "rej_at_effs30"):
            subprocess.run([sys.executable, str(here / "plot_results.py"), "--out", str(out),
                            "--metric", metric], cwd=REPO, check=False)
        tasks = sorted({r["task"] for r in rows})
        cmd = [sys.executable, str(here / "replot_history.py")]
        for t in tasks:
            cmd += ["--task-root", str(out / t)]
        subprocess.run(cmd, cwd=REPO, check=False, stdout=subprocess.DEVNULL)
        print(f"replotted loss.png of every finished run in {', '.join(tasks)}")


def completion_report(out: Path) -> None:
    """Finished / running / pending / FAILED jobs, from this output root's sbatch scripts.

    A job without results is RUNNING or PENDING if ``squeue --me`` lists it
    (one call), otherwise FAILED, with the reason read from its latest Slurm
    log (time limit, cancelled, out of memory, or the last Python exception
    line); no log at all = never submitted. Writes ``unfinished_jobs.txt``
    (all unfinished) and ``failed_jobs.tsv`` (name, job id, reason)."""
    import re

    scripts = sorted((out / "sbatch").glob("*.sh"))
    if not scripts:
        return
    queued: Dict[str, str] = {}
    try:
        q = subprocess.run(["squeue", "--me", "-h", "-o", "%j %T"], capture_output=True,
                           text=True, timeout=60)
        for line in q.stdout.splitlines():
            name, state = line.split()[:2]
            queued[name] = state
    except (OSError, subprocess.SubprocessError, ValueError):
        print("[warn] squeue unavailable: queued jobs are reported as failed")
    acct: Dict[str, Tuple[int, str]] = {}   # latest Slurm job per name (for jobs without a log)
    try:
        a = subprocess.run(["sacct", "-X", "-n", "-P", "-S", "now-14days", "--format=JobID,JobName,State"],
                           capture_output=True, text=True, timeout=60)
        for line in a.stdout.splitlines():
            jid, jname, jstate = line.split("|")[:3]
            if jid.isdigit() and (jname not in acct or int(jid) > acct[jname][0]):
                acct[jname] = (int(jid), jstate.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    logs = out / "slurm_logs"
    status: Dict[str, Dict[str, int]] = {}
    missing, failed = [], []
    for sh in scripts:
        mk = re.search(r"mkdir -p (\S+)", sh.read_text())
        if not mk:
            continue
        d = Path(mk.group(1))
        done = (d / "test_metrics.json").exists() or (d / "cwola_metrics.json").exists()
        name = f"BENCH-{sh.stem}"
        if done:
            state = "done"
        elif name in queued:
            state = "running" if queued[name] in ("RUNNING", "COMPLETING", "CONFIGURING") else "pending"
        else:
            state = "failed"
            jid, reason = failure_reason(logs, name)
            if jid == "-" and name in acct:   # e.g. log could not be written (disk quota)
                jid, reason = str(acct[name][0]), f"no log; Slurm state {acct[name][1]}"
            failed.append((sh.stem, jid, reason))
        if state != "done":
            missing.append(sh.stem)
        st = status.setdefault(sh.stem.split("-")[0], {})
        st[state] = st.get(state, 0) + 1
    tot: Dict[str, int] = {}
    for st in status.values():
        for k, v in st.items():
            tot[k] = tot.get(k, 0) + v
    n = sum(tot.values())
    print(f"jobs: {n} | " + "  ".join(f"{k} {tot.get(k, 0)}" for k in ("done", "running", "pending", "failed")))
    for task, st in sorted(status.items()):
        print(f"  {task:10s} " + "  ".join(f"{k} {st.get(k, 0)}" for k in ("done", "running", "pending", "failed")))
    (out / "unfinished_jobs.txt").write_text("\n".join(missing) + ("\n" if missing else ""))
    (out / "failed_jobs.tsv").write_text("job\tslurm_id\treason\n" +
                                         "".join(f"{a}\t{b}\t{c}\n" for a, b, c in failed))
    if failed:
        print(f"FAILED jobs ({len(failed)}) -> {out / 'failed_jobs.tsv'}")
        for a, b, c in failed[:20]:
            print(f"  {a}  [{b}]  {c}")
        if len(failed) > 20:
            print(f"  ... {len(failed) - 20} more")


def failure_reason(logs: Path, name: str) -> Tuple[str, str]:
    """(slurm job id, short reason) from the newest ``<name>.<id>.err/.out`` pair."""
    errs = sorted(logs.glob(f"{name}.*.err"), key=lambda f: f.stat().st_mtime)
    outs = sorted(logs.glob(f"{name}.*.out"), key=lambda f: f.stat().st_mtime)
    if not errs and not outs:
        return "-", "no log: never submitted (or log archived)"
    newest = (errs or outs)[-1]
    jid = newest.name[len(name) + 1:].split(".")[0]
    text = ""
    for f in (logs / f"{name}.{jid}.err", logs / f"{name}.{jid}.out"):
        if f.exists():
            text += f.read_text(errors="replace")[-200_000:]
    if "DUE TO TIME LIMIT" in text:
        return jid, "time limit"
    if re.search(r"oom-kill|OUT_OF_MEMORY|Out Of Memory", text):
        return jid, "host out of memory"
    if "CANCELLED" in text:
        return jid, "cancelled"
    exc = [l.strip() for l in text.splitlines()
           if re.match(r"\s*([A-Za-z_][\w.]*(Error|Exception)|KeyboardInterrupt)\b", l)]
    if exc:
        return jid, exc[-1][:200]
    return jid, "no result file and not in queue (see log)"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default="qcd,sm4,loco", help="qcd, sm4, loco (all 10), loco_<Class>, all")
    p.add_argument("--methods", default=",".join(ALL_METHODS))
    p.add_argument("--seeds", default="0")
    p.add_argument("--cwola-fractions", default="1e-4,3e-4,1e-3,3e-3,1e-2",
                   help="Signal fractions for weak supervision (IAD ParT, HL BDT, linear probes).")
    p.add_argument("--contamination-fractions", default="0",
                   help="Contamination of the unsupervised training set, e.g. 0,1e-3,1e-2.")
    p.add_argument("--contamination-labels", default="",
                   help="Short names of injected classes (default: every task signal).")
    p.add_argument("--iad-truth", action="store_true", help="Also train the truth-label ParT ceiling.")
    p.add_argument("--iad-truth-fractions", default="1e-2",
                   help="Signal fractions for the truth-label ceiling (comma list, as spelled in "
                        "--cwola-fractions, or 'all').")
    p.add_argument("--iad-epochs", type=int, default=20)
    p.add_argument("--lejepa-extra", default="", help="Extra args appended to the LeJEPA command.")
    p.add_argument("--lejepa-classification-weight", type=float, default=0.1)
    p.add_argument("--data-root", default=os.environ.get("JETCLASS_ROOT",
                                                         "/HEP/export/home/lwang223/JetClass/JetClass/Pythia"))
    p.add_argument("--out", default=str(REPO / "runs" / "benchmark"))
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--mode", choices=["print", "local", "sbatch"], default="print")
    p.add_argument("--smoke", action="store_true", help="Tiny data and step counts (pipeline test).")
    p.add_argument("--force", action="store_true", help="Re-run jobs whose result already exists.")
    p.add_argument("--aggregate", action="store_true",
                   help="Collect CSVs, report completion, draw result figures and loss curves.")
    p.add_argument("--no-plots", action="store_true", help="With --aggregate: CSVs and report only.")
    p.add_argument("--partition", default="gpu-he")
    p.add_argument("--account", default="ssrinath-gcondo")
    p.add_argument("--cpus", type=int, default=6)
    p.add_argument("--mem", default="128g")
    p.add_argument("--conda-env", default="jet-cu128",
                   help="Env with torch 2.7.1+cu128 (Ampere/Lovelace/Hopper/Blackwell kernels).")
    p.add_argument("--constraint", default="",
                   help="Slurm --constraint (default: any gpu-he GPU). With the old 'jet' env "
                        "(torch 2.6+cu124) use 'hopper|ampere|lovelace'.")
    a = p.parse_args()
    if a.aggregate:
        aggregate(a)
        return
    jobs = build_jobs(a)
    todo = [j for j in jobs if a.force or not j.done_file.exists()]
    print(f"{len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run.")
    if a.mode == "print":
        for j in todo:
            print(f"\n# {j.name}  (~{j.hours} h walltime)\n{j.shell()}")
    elif a.mode == "local":
        run_local(todo, a)
    else:
        submit = write_sbatch(todo, a)
        print(f"Wrote {len(todo)} sbatch scripts. Review them, then run:\n  bash {submit}")


if __name__ == "__main__":
    main()
