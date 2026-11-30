"""Write the benchmark's training-event manifest for a task (used by
step-level trainers such as LeJEPA via ``--train-manifest``).

The manifest is the same as every other method's training pool: the first
``--n-train`` background events of the "train" role, split evenly over the
task's background classes (plus injected signal if contamination is set).
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import common as C


def main():
    p = argparse.ArgumentParser(description=__doc__)
    C.DataConfig.add_arguments(p)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cfg = C.DataConfig.from_args(args)
    task = C.get_task(args.task)
    segs = C.training_segments(cfg, task, args.contamination_label,
                               args.contamination_fraction, args.injection_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    C.save_manifest(args.out, train=segs)
    print(f"[manifest] {args.task}: {sum(s.num_events for s in segs)} events, "
          f"{len(segs)} segments -> {args.out}")


if __name__ == "__main__":
    main()
