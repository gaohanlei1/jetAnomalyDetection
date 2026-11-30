"""Evaluate a trained LeJEPA / semi-sup-triplet ParT run on the benchmark.

The backbone is trained with scripts/run_train_lejepa_part.py (its own
step-level streaming of the task-background shards; see the launcher for the
exact command). This script loads the FINAL model ``<run_dir>/last_model.pth``
(no checkpoint selection, as for every benchmark method) and computes
the shared frozen-representation scores (kNN, Mahalanobis) and, optionally,
the linear CWoLa probe on the fixed benchmark test set. kNN / Mahalanobis are
computed both on the representation-head output (the SIGReg space; plain score
names, e.g. ``knn30``) and on the pre-projector final CLS state (the backbone
embedding the official LeJEPA evaluates; ``cls_knn30`` ...). The linear CWoLa
probe is run on both as well (cwola_metrics.json: ``results`` = representation
head, ``results_by_rep["cls"]`` = backbone embedding).
"""
import argparse
from pathlib import Path
import sys
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import common as C
from scripts.lejepa_run import LeJEPARun


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, default=None)
    args = p.parse_args()
    cfg, task, out = C.prepare_run(args, "lejepa")
    ckpt = args.checkpoint or args.run_dir / "last_model.pth"
    run = LeJEPARun(argparse.Namespace(run_dir=args.run_dir, checkpoint=ckpt,
                                       dataset_root=None,
                                       batch_size=args.eval_batch_size, num_workers=args.num_workers,
                                       device=None))
    if sorted(run.backgrounds) != sorted(task.backgrounds):
        warnings.warn(f"Run backgrounds {run.backgrounds} differ from task {task.backgrounds}.")
    features = list(run.summary["particle_features"])
    cfg.max_num_particles = int(run.summary.get("max_num_particles", cfg.max_num_particles))
    C.write_json(out / "backbone.json", {"run_dir": str(args.run_dir), "summary": run.summary})
    encode = lambda b: run.encode_both(b, precision="fp32")   # fp32 test-time forward (training: bf16)
    C.post_training_eval(encode, features, cfg, task, out, run.device, args)


if __name__ == "__main__":
    main()
