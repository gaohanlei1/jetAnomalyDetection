"""Fully supervised ceiling: the OFFICIAL pretrained 10-class JetClass ParT.

Checkpoint: benchmark/assets/ParT_full.pt from jet-universe/particle_transformer
(trained on all 100M JetClass training jets, all 10 labels). For a task with
backgrounds B the per-signal score is the likelihood ratio
    log p(s) - log sum_{b in B} p(b),
and "sup_all" uses log sum_{s in S} p(s) - log sum_{b in B} p(b).
No training. This is an upper bound that has seen labelled signal.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark import common as C
from models.part_baselines import PART_DATASET_FEATURES, load_pretrained_jetclass_part, part_forward


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--checkpoint", default=str(Path(__file__).parent / "assets" / "ParT_full.pt"))
    args = p.parse_args()
    cfg, task, out = C.prepare_run(args, "supervised_part_official")
    dev = C.get_device()
    model = load_pretrained_jetclass_part(args.checkpoint, dev)

    def fn(b):   # fp32 (benchmark convention: every test-time forward pass is fp32)
        return {"logp": torch.log_softmax(part_forward(model, b).float(), -1)}

    test = C.collect(C.make_loader(C.test_segments(cfg), PART_DATASET_FEATURES, batch_size=args.eval_batch_size,
                                   shuffle=False, num_workers=args.num_workers), fn, dev)
    logp = torch.as_tensor(test["logp"])
    bkg = [C.CLASSES.index(c) for c in task.backgrounds]
    sig = [C.CLASSES.index(c) for c in task.signals]
    lb = torch.logsumexp(logp[:, bkg], 1)
    scores = {f"sup_{C.SHORT[C.CLASSES[i]]}": (logp[:, i] - lb).numpy() for i in sig}
    scores["sup_all"] = (torch.logsumexp(logp[:, sig], 1) - lb).numpy()
    acc = float((logp.argmax(1).numpy() == test["label"]).mean())
    print(f"[supervised] 10-class accuracy on the benchmark test set: {acc:.4f}")
    C.finalize(out, task, scores, test["label"], extra={"ten_class_accuracy": acc})


if __name__ == "__main__":
    main()
