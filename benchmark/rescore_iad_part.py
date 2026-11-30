"""Re-score finished IAD ParT runs in fp32 from their saved final model.

Runs trained before the fix scored the test set under bf16 autocast; weak-label
logit differences are O(1e-5), below bf16 resolution, so their test_metrics.json
show AUC ~0.5 (~2 distinct scores). This loads ``last_model.pt`` (the same final
model), scores the fixed benchmark test set in fp32 and rewrites test_metrics.json
(the bf16 metrics are kept as ``test_metrics_bf16.json``). Runs whose metrics
already say ``score_dtype: fp32`` are skipped. No retraining.

    python benchmark/rescore_iad_part.py --root runs/benchmark [--task qcd ...]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark import common as C
from models.part_baselines import PART_DATASET_FEATURES, build_official_part, part_forward


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("runs/benchmark"))
    p.add_argument("--task", action="append", default=None, help="Limit to these tasks (repeatable).")
    p.add_argument("--data-root", default="/HEP/export/home/lwang223/JetClass/JetClass/Pythia")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=2048)
    a = p.parse_args()
    dev = C.get_device()
    runs = sorted(a.root.glob("*/iad_part_*/*/eps*/seed*/last_model.pt"))
    if a.task:
        runs = [r for r in runs if r.relative_to(a.root).parts[0] in a.task]
    todo = []
    for ck in runs:
        mf = ck.parent / "test_metrics.json"
        if mf.exists() and json.loads(mf.read_text()).get("score_dtype") != "fp32":
            todo.append(ck.parent)
    print(f"{len(todo)} runs to re-score (of {len(runs)} with a final model)", flush=True)
    test = None
    for run in todo:
        old = json.loads((run / "test_metrics.json").read_text())
        task = C.get_task(old["task"]["name"])
        if test is None:   # the test set is shared by every task: load it once (on CPU)
            bp = C.base_parser("rescore")
            cfg = C.DataConfig.from_args(bp.parse_args(["--task", task.name, "--data-root", a.data_root,
                                                        "--output-dir", str(run)]))
            loader = C.make_loader(C.test_segments(cfg), PART_DATASET_FEATURES, batch_size=a.batch_size,
                                   shuffle=False, num_workers=a.num_workers)
            test = list(loader)
        model = build_official_part(2).to(dev)
        model.load_state_dict(torch.load(run / "last_model.pt", map_location=dev))
        model.eval()
        s, y = [], []
        with torch.no_grad():
            for b in test:
                b = C.to_device(b, dev)
                lg = part_forward(model, b).float()          # fp32, no autocast
                s.append((lg[:, 1] - lg[:, 0]).cpu())
                y.append(b["y"].argmax(-1).cpu())
        scores = torch.cat(s).numpy()
        labels = torch.cat(y).numpy()
        shutil.copy(run / "test_metrics.json", run / "test_metrics_bf16.json")
        name = next(iter(old["metrics"]))
        extra = {k: v for k, v in old.items() if k not in ("task", "metrics")}
        extra["score_dtype"] = "fp32"
        print(f"== {run.relative_to(a.root)}", flush=True)
        C.finalize(run, task, {name: scores}, labels, extra=extra)


if __name__ == "__main__":
    main()
