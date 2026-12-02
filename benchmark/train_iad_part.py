"""Weakly supervised (CWoLa / idealised AD) official ParT trained from scratch.

mixture   = task-background training pool + K injected signal events (label 1)
reference = disjoint task-background reference pool                (label 0)
K = round(eps * N / (1 - eps)), so eps = S / (S + B) inside the mixture.
``--label-mode truth`` trains on the true signal/background labels of exactly
the same events (fully supervised ceiling at the same data budget).

ParT hyper-parameters are the official JetClass ones (example_ParticleTransformer.py,
train_JetClass.sh): Ranger (RAdam + Lookahead), batch 512, weaver ``flat+decay``
schedule (kept), mixed precision (bf16 here). Start LR: official 1e-3 for true labels;
1e-4 for WEAK labels -- at 1e-3 the weak-label fit stays at the trivial prior
solution (validation loss at ln 2; qcd/Hbb eps=1e-2: AUC 0.79), at 1e-4 it learns the
signal (val loss 0.6917 < ln 2 = 0.6931, AUC 0.98). The choice is supported by the
weak-label validation loss, which needs no signal truth labels. Training is one pass
over the common 10M pool (5M mixture + K signal vs 5M reference; ~19.5k steps
at batch 512) split into 20 schedule epochs. The FINAL model is scored (no
checkpoint selection): every jet is seen once, so there is no overfitting to
stop, the flat+decay LR ends at 1% of its start, and the weak-label validation
loss stays within ~1e-5 of ln 2 (signal enters only at O(eps^2)), so a
best-validation pick is noise (it chose epochs 1-3 of 20 in some runs). The
validation loss is still computed and logged.
Initialisation: the 2022 paper code's (PyTorch defaults + nn.MultiheadAttention
xavier in_proj), not the weaver-core >= 0.5 moco/fix_init default.
Score = logit(1) - logit(0), computed in fp32 (training uses bf16 autocast).
"""
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import common as C
from models.part_baselines import (PART_DATASET_FEATURES, build_official_part, flat_decay_lambda,
                                   part_forward)
from models.weaver_optim import Ranger


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--signal", required=True, help="Signal class, e.g. Hbb or label_Hbb.")
    p.add_argument("--signal-fraction", type=float, required=True)
    p.add_argument("--label-mode", choices=["weak", "truth"], default="weak")
    p.add_argument("--epochs", type=int, default=20,
                   help="Schedule epochs (flat+decay, validation/model selection); the common "
                        "jet budget is split evenly over them.")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=None,
                   help="Start LR of the official Ranger flat+decay schedule. Default: 1e-3 (official) "
                        "for --label-mode truth, 1e-4 for weak labels (see module docstring).")
    args = p.parse_args()
    if args.lr is None:
        args.lr = 1e-3 if args.label_mode == "truth" else 1e-4
    signal = args.signal if args.signal.startswith("label_") else C.FROM_SHORT[args.signal]
    # The mixture contamination IS the weak-supervision signal.
    args.contamination_label, args.contamination_fraction = signal, args.signal_fraction
    cfg, task, out = C.prepare_run(args, f"iad_part_{args.label_mode}")
    if signal in task.backgrounds:
        raise ValueError(f"{signal} is a background of task {task.name}.")
    dev = C.get_device()
    bf16 = not args.no_bf16

    # Same 10M pool as every method: first half (+ K signal) = mixture,
    # second half = reference.
    mix, ref = C.weak_halves(cfg, task)
    n_mix_bg = sum(s.num_events for s in mix)
    mix = mix + C.injected_segments(cfg, signal, C.num_injected(n_mix_bg, args.signal_fraction),
                                    "inject", args.injection_seed, weak=1)
    val_bg = C.background_segments(cfg, task, "val", cfg.n_val)
    val_ref, val_mix = C.halve_by_label(val_bg)
    val_ref, val_mix = C.relabel(val_ref, 0), C.relabel(val_mix, 1)
    val_mix += C.injected_segments(cfg, signal, C.num_injected(cfg.n_val // 2, args.signal_fraction),
                                   "val_inject", args.injection_seed, weak=1)
    C.save_manifest(out / "manifest.json", mixture=mix, reference=ref, val_reference=val_ref,
                    val_mixture=val_mix)
    # One pass over the 10M pool (+ K signal) at the official batch 512
    # (~19.5k steps), spread over --epochs schedule epochs (weaver flat+decay,
    # validated per epoch).
    n_events = sum(s.num_events for s in mix + ref)
    total_steps = args.max_steps or n_events // args.batch_size
    steps_per_epoch = max(1, total_steps // args.epochs)
    loader = C.make_loader(mix + ref, PART_DATASET_FEATURES, batch_size=args.batch_size, shuffle=True,
                           infinite=True, num_workers=args.num_workers, seed=args.seed, drop_last=True)
    val_batches = C.cached_batches(C.make_loader(val_ref + val_mix, PART_DATASET_FEATURES, batch_size=1024,
                                                 shuffle=False, num_workers=2))
    model = build_official_part(2).to(dev)
    opt = Ranger(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, flat_decay_lambda(args.epochs))
    hist = C.History(["total_loss"], out, f"IAD ParT ({args.label_mode}) {C.SHORT[signal]} eps={args.signal_fraction:g}", batch_size=args.batch_size)
    target = (lambda b: b["weak"].long()) if args.label_mode == "weak" else \
             (lambda b: (b["y"].argmax(-1) == C.CLASSES.index(signal)).long())
    it = C.infinite_batches(loader)
    step, t0 = 0, time.time()
    for epoch in range(args.epochs):
        model.train()
        for _ in range(steps_per_epoch):
            batch = C.to_device(next(it), dev)
            with C.autocast(dev, bf16):
                logits = part_forward(model, batch)
            loss = F.cross_entropy(logits.float(), target(batch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.log_train({"total_loss": loss.item()})
            step += 1
            if step % 500 == 0:
                hist.flush_train()
            if step >= total_steps:
                break
        sched.step()
        model.eval()
        with torch.no_grad():
            tot, n = 0.0, 0
            for b in val_batches:
                b = C.to_device(b, dev)
                with C.autocast(dev, bf16):
                    lg = part_forward(model, b)
                tot += F.cross_entropy(lg.float(), target(b), reduction="sum").item()
                n += len(lg)
        vl = tot / max(1, n)
        if not hist.train["total_loss"]:
            hist.flush_train()
        hist.log_val({"total_loss": vl}, step)
        hist.plot()
        print(f"[iad_part] epoch {epoch} step {step} val {vl:.5f} ({time.time()-t0:.0f}s)", flush=True)
        if step >= total_steps:
            break
    torch.save(model.state_dict(), out / "last_model.pt")
    C.write_json(out / "history.json", hist.to_dict())
    model.eval()   # final model, no checkpoint selection

    def score(b):
        # fp32, NOT bf16: weakly supervised ParT logit differences across jets are O(1e-5),
        # below bf16 resolution -- under autocast the whole test set collapses to ~2 distinct
        # scores (AUC 0.5) although the fp32 score of the same model separates the signal.
        lg = part_forward(model, b).float()
        return {"s": lg[:, 1] - lg[:, 0]}

    test = C.collect(C.make_loader(C.test_segments(cfg), PART_DATASET_FEATURES, batch_size=args.eval_batch_size,
                                   shuffle=False, num_workers=args.num_workers), score, dev)
    C.finalize(out, task, {f"iad_part_{args.label_mode}": test["s"]}, test["label"],
               extra={"signal": C.SHORT[signal], "signal_fraction": args.signal_fraction,
                      "num_injected": C.num_injected(n_mix_bg, args.signal_fraction),
                      "label_mode": args.label_mode, "score_dtype": "fp32"})


if __name__ == "__main__":
    main()
