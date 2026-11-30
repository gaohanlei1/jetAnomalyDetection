"""One-class Deep SVDD (Ruff et al. 2018) on jet images.

Official CIFAR-10 settings (README of lukasruff/Deep-SVDD-PyTorch):
AE pre-training Adam lr 1e-4, 350 epochs, LR milestone 250 (x0.1), batch 200,
weight decay 0.5e-6; Deep SVDD Adam lr 1e-4, 150 epochs, milestone 50,
batch 200, weight decay 0.5e-6; centre c = mean initial output, |c_i| >= 0.1.
Pre-processing: per-image global contrast normalisation (l1) followed by a
min-max scaling whose min/max are computed on the normal training data.
Benchmark: one pass over the common 10M-jet pool (50,000 steps at batch 200,
images built on the fly), split AE : SVDD = 350 : 150 epochs on disjoint
consecutive jets; a schedule epoch is 100 steps, LR milestones (epoch 250 /
50) unchanged in epoch units. Min-max constants: statistics pass over the
pool; centre c: mean initial output on the first 1M jets.
Precision: AE pre-training under bf16 autocast; the SVDD phase, the centre c
and the test distances run in fp32.
"""
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark import common as C
from benchmark.image_data import batched, image_stream, images, stream_reduce
from models.jet_image_models import DeepSVDDLeNetAE, DeepSVDDLeNet, global_contrast_normalization_l1


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--ae-epochs", type=int, default=350)
    p.add_argument("--ae-milestone", type=int, default=250)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--milestone", type=int, default=50)
    args = p.parse_args()
    cfg, task, out = C.prepare_run(args, "deep_svdd")
    dev = C.get_device()
    bf16 = not args.no_bf16
    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    C.save_manifest(out / "manifest.json", train=train_segs)
    # min-max constants over the whole (GCN-l1) training pool, as in the official
    # preprocessing; a statistics pass only (no training).
    gcn = global_contrast_normalization_l1
    stats = list(stream_reduce(train_segs, dev, lambda im: (float(gcn(im).min()), float(gcn(im).max())),
                               num_workers=args.num_workers))
    lo, hi = min(a for a, _ in stats), max(b for _, b in stats)
    prep = lambda x: (gcn(x) - lo) / (hi - lo)
    print(f"[dsvdd] min-max over {len(stats)} batches: [{lo:.4g}, {hi:.4g}]", flush=True)
    hist = C.History(["total_loss"], out, "Deep SVDD (one-class)", batch_size=200,
                     stage="AE pre-training")
    raw = image_stream(train_segs, dev, 200, num_workers=args.num_workers, seed=args.seed)
    stream = (prep(x) for x in raw)   # ONE pass shared by both phases (disjoint jets)
    # Common 10M-jet single pass at batch 200 split AE : SVDD = 350 : 150 epochs
    # (paper); one schedule epoch = budget / 500 steps, milestones unchanged.
    ae_share = args.ae_epochs / (args.ae_epochs + args.epochs)
    ae_epoch_steps = max(1, C.budget_steps(args, 200, ae_share) // args.ae_epochs)
    epoch_steps = max(1, C.budget_steps(args, 200, 1 - ae_share) // args.epochs)
    t0 = time.time()

    # ---------------- AE pre-training ----------------
    ae = DeepSVDDLeNetAE().to(dev)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-4, weight_decay=0.5e-6)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[args.ae_milestone], gamma=0.1)
    step = 0
    for epoch in range(args.ae_epochs):
        ae.train()
        for _ in range(ae_epoch_steps):
            xb = next(stream)
            with C.autocast(dev, bf16):
                rec = ae(xb)
            loss = (rec.float() - xb).pow(2).flatten(1).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.log_train({"total_loss": loss.item()})
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        sched.step()
        hist.flush_train()
        hist.log_val({"total_loss": hist.train["total_loss"][-1]}, step)
        if epoch % 10 == 0:
            hist.plot()
            print(f"[dsvdd-ae] epoch {epoch} loss {hist.train['total_loss'][-1]:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    # ---------------- Deep SVDD ----------------
    hist.set_stage("Deep SVDD", 200)
    net = DeepSVDDLeNet().to(dev)
    net.load_state_dict({k.removeprefix("encoder."): v for k, v in ae.state_dict().items()
                         if k.startswith("encoder.")})
    net.eval()
    # centre c = mean initial network output; estimated on the first 1M jets of
    # the pool (official: whole training set).
    c_segs = C.first_events(train_segs, min(1_000_000, cfg.n_train))
    # SVDD phase, centre and scores in fp32: the objective is a distance
    # between nearly equal vectors, which bf16 rounding would swamp.
    with C.autocast(dev, False):
        outs = list(stream_reduce(c_segs, dev, lambda im: (net(prep(im)).float().sum(0), len(im)),
                                  num_workers=args.num_workers))
    c = (sum(o for o, _ in outs) / sum(n for _, n in outs)).detach()
    eps = 0.1
    c[(c.abs() < eps) & (c < 0)] = -eps
    c[(c.abs() < eps) & (c > 0)] = eps
    opt = torch.optim.Adam(net.parameters(), lr=1e-4, weight_decay=0.5e-6)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[args.milestone], gamma=0.1)
    step = 0
    for epoch in range(args.epochs):
        net.train()
        for _ in range(epoch_steps):
            xb = next(stream)
            z = net(xb)                       # fp32 (see above)
            loss = (z.float() - c).pow(2).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.log_train({"total_loss": loss.item()})
            step += 1
            if args.max_steps and step >= args.max_steps:
                break
        sched.step()
        hist.flush_train()
        hist.log_val({"total_loss": hist.train["total_loss"][-1]}, step)
        if epoch % 10 == 0:
            hist.plot()
            print(f"[dsvdd] epoch {epoch} loss {hist.train['total_loss'][-1]:.4e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if args.max_steps and step >= args.max_steps:
            break
    torch.save({"net": net.state_dict(), "c": c, "minmax": (lo, hi)}, out / "last_model.pt")
    C.write_json(out / "history.json", hist.to_dict())
    net.eval()
    x_te, labels = images(C.test_segments(cfg), dev, num_workers=args.num_workers)
    x_te = prep(x_te)
    with C.autocast(dev, False):
        scores = {"svdd_dist": batched(lambda x: (net(x).float() - c).pow(2).sum(1), x_te)}
    C.finalize(out, task, scores, labels)


if __name__ == "__main__":
    main()
