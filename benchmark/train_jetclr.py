"""JetCLR (official recipe) on a benchmark task; scores = kNN / Mahalanobis on h.

Paper defaults: 100k training jets, 500 epochs, batch 128, Adam 5e-5
(-> 390,625 steps). Example:
    python benchmark/train_jetclr.py --task qcd --output-dir runs/bench/qcd/jetclr/s0
Benchmark: one pass over the common 10M-jet pool (78,125 steps at batch 128)
with the paper optimiser and constant LR.
"""
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark import common as C
from models.jetclr_official import (JETCLR_DATASET_FEATURES, JetCLRConfig, JetCLRTransformer,
                                    contrastive_loss, jetclr_views, prepare_jets, rescale)


def main():
    p = C.base_parser(__doc__)
    args = p.parse_args()
    cfg_m = JetCLRConfig()
    cfg, task, out = C.prepare_run(args, "jetclr")
    dev = C.get_device()
    bf16 = not args.no_bf16
    # one pass over the 10M pool at the paper batch size; constant LR (paper)
    steps_per_epoch = C.paper_epoch_steps(cfg_m.paper_train_size, cfg_m.batch_size)
    total_steps = C.budget_steps(args, cfg_m.batch_size)
    epochs = total_steps / steps_per_epoch

    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    val_segs = C.validation_segments(cfg, task, n_events=min(cfg.n_val, 20_000))
    C.save_manifest(out / "manifest.json", train=train_segs, val=val_segs)
    loader = C.make_loader(train_segs, JETCLR_DATASET_FEATURES, cfg_m.batch_size, shuffle=True,
                           infinite=True, num_workers=args.num_workers, seed=args.seed, drop_last=True)
    val_loader = C.cached_batches(C.make_loader(val_segs, JETCLR_DATASET_FEATURES, cfg_m.batch_size,
                                                shuffle=False, num_workers=2, drop_last=True))

    model = JetCLRTransformer(cfg_m).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_m.learning_rate)
    hist = C.History(["total_loss"], out, "JetCLR (official recipe)", batch_size=cfg_m.batch_size)
    print(f"[jetclr] {sum(p.numel() for p in model.parameters())/1e6:.2f}M params, "
          f"{total_steps} steps x {cfg_m.batch_size} = {total_steps * cfg_m.batch_size} jets ({epochs:.1f} paper epochs)")

    if args.eval_only:   # re-evaluate the saved final model, no training
        model.load_state_dict(torch.load(out / "last_model.pt", map_location=dev))
    else:
        def step_loss(batch, train=True):
            x = prepare_jets(batch["x"], batch["mask"], cfg_m.nconstit)
            x_i, x_j = jetclr_views(x, cfg_m)
            with C.autocast(dev, bf16):
                z_i, z_j = model(x_i), model(x_j)
            return contrastive_loss(z_i, z_j, cfg_m.temperature)

        it = C.infinite_batches(loader)
        log_every = max(1, min(steps_per_epoch, 2000))
        t0 = time.time()
        best_state = None
        for step in range(1, total_steps + 1):
            model.train()
            batch = C.to_device(next(it), dev)
            loss = step_loss(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.log_train({"total_loss": loss.item()})
            if step % log_every == 0 or step == total_steps:
                hist.flush_train()
                model.eval()
                with torch.no_grad():
                    vals = [step_loss(C.to_device(b, dev), False).item() for b in val_loader]
                vl = sum(vals) / max(1, len(vals))
                if hist.log_val({"total_loss": vl}, step):
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                hist.plot()
                print(f"[jetclr] step {step}/{total_steps} train {hist.train['total_loss'][-1]:.4f} "
                      f"val {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(model.state_dict(), out / "last_model.pt")
        torch.save(best_state, out / "best_model.pt")
        C.write_json(out / "history.json", hist.to_dict())
    # Representation = h of the last model (the paper evaluates the final model).
    model.eval()

    @torch.no_grad()
    def encode(batch):
        x = rescale(prepare_jets(batch["x"], batch["mask"], cfg_m.nconstit), cfg_m)
        return model.encode(x).float()   # fp32 at test time (training: bf16 autocast)

    C.post_training_eval(encode, JETCLR_DATASET_FEATURES, cfg, task, out, dev, args)


if __name__ == "__main__":
    main()
