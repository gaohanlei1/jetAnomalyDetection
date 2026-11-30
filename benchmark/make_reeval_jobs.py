"""Write sbatch scripts that re-evaluate FINISHED benchmark runs in place (no retraining).

Benchmark convention (see benchmark/README.md): training uses bf16 autocast, every
test-time forward pass / score is fp32, and the frozen-representation linear CWoLa
probe uses the full 5M + 5M halves of the training pool (one pass). Runs evaluated
before that convention are re-evaluated from their saved final model:

  jetclr / jbot / anomalyclr / cnn_ae : the run's own command + ``--eval-only``
  lejepa                              : only the ``eval_lejepa.py`` line
  supervised                          : the command again (no training anyway)
  iad_part (weak / truth)             : ``rescore_iad_part.py --task <task>`` (one job per task)

A run is selected when its result file exists and is not yet fp32 (and, for probe
methods, the probe is not the 5M single-pass one). Unfinished runs are skipped:
pending jobs already use the new code; re-run this script after running jobs finish.
Nothing is submitted: review ``<out>/reeval/*.sh`` and run ``submit_reeval.sh``.

    python benchmark/make_reeval_jobs.py --out runs/benchmark
"""
import argparse
import json
import re
from pathlib import Path

PROBE_METHODS = {"jetclr", "jbot", "anomalyclr", "lejepa"}
TRAIN_SCRIPTS = {"jetclr", "jbot", "anomalyclr", "cnn_ae"}
HOURS = {"jetclr": 8, "jbot": 6, "anomalyclr": 6, "lejepa": 6, "cnn_ae": 2, "supervised": 2, "iad": 12}


def needs_reeval(d: Path, method: str) -> bool:
    tm = d / "test_metrics.json"
    if not tm.exists():
        return False                                  # unfinished: new code applies when it runs
    if json.loads(tm.read_text()).get("eval_dtype") != "fp32":
        return True
    if method in PROBE_METHODS:
        cw = d / "cwola_metrics.json"
        return not cw.exists() or not str(json.loads(cw.read_text()).get("probe", "")).startswith("single pass")
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    a = p.parse_args()
    out = a.out.resolve()
    rdir = out / "reeval"
    rdir.mkdir(exist_ok=True)
    for old in rdir.glob("*.sh"):
        old.unlink()
    written, iad_tasks = [], set()
    for sh in sorted((out / "sbatch").glob("*.sh")):
        if sh.stem.startswith(("submit", "reeval")):
            continue
        txt = sh.read_text()
        mk = re.search(r"mkdir -p (\S+)", txt)
        if not mk:
            continue
        d = Path(mk.group(1))
        task, method = sh.stem.split("-")[:2]
        if method in ("iad_weak", "iad_truth"):
            tm = d / "test_metrics.json"
            if tm.exists() and json.loads(tm.read_text()).get("score_dtype") != "fp32":
                iad_tasks.add(task)
            continue
        if method not in TRAIN_SCRIPTS | {"lejepa", "supervised"} or not needs_reeval(d, method):
            continue
        header, body = txt.split("set -e\n", 1)
        lines = [l for l in body.splitlines() if l.startswith("python")]
        if method == "lejepa":
            lines = [l for l in lines if "eval_lejepa.py" in l]
        elif method in TRAIN_SCRIPTS:
            lines = [l + " --eval-only" for l in lines]
        written.append(_write(rdir, sh.stem, header, lines, HOURS[method]))
    # IAD: one rescoring job per task (header of any GPU script of that task)
    for task in sorted(iad_tasks):
        src = next((out / "sbatch").glob(f"{task}-iad_weak-*.sh"))
        header = src.read_text().split("set -e\n", 1)[0]
        line = (f"python -u {Path(__file__).resolve().parent / 'rescore_iad_part.py'} "
                f"--root {out} --task {task}")
        written.append(_write(rdir, f"{task}-iad_rescore", header, [line], HOURS["iad"]))
    sub = rdir / "submit_reeval.sh"
    sub.write_text("#!/bin/bash\n" + "".join(f"sbatch {w}\n" for w in written))
    sub.chmod(0o755)
    print(f"wrote {len(written)} re-evaluation scripts to {rdir} (submit: {sub})")
    for w in written:
        print("  ", w.name)


def _write(rdir: Path, stem: str, header: str, lines, hours: int) -> Path:
    header = re.sub(r"#SBATCH --job-name='BENCH-[^']*'", f"#SBATCH --job-name='REEVAL-{stem}'", header)
    header = re.sub(r"#SBATCH -t \S+", f"#SBATCH -t {hours}:00:00", header)
    path = rdir / f"{stem}.sh"
    path.write_text(header + "set -e\n" + "\n".join(lines) + "\n")
    return path


if __name__ == "__main__":
    main()
