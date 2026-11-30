"""Jet-image CNN autoencoder of Farina, Nakai, Shih (arXiv:1808.08992).

Paper: 100k training jets, Adam (Keras defaults), batch 1024, early stopping
with patience 3 / min_delta 0 on the validation loss. Score = per-image MSE.
Benchmark: one pass over the common 10M-jet pool = 9,765 steps at batch 1024
(images built on the fly), run in full (equal data for every method). The FINAL
weights are scored (single pass: no overfitting to stop). The validation loss is
logged every paper epoch of ceil(100k/1024) steps, and the point where Keras
EarlyStopping (patience 3) would have stopped is recorded with its weights in
early_stop_model.pt for reference only: with ~98-step epochs the validation loss
is noisy and patience 3 triggers far too early.
"""
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from benchmark import common as C
from benchmark.image_data import batched, image_stream, images
from models.jet_image_models import FarinaCNNAE


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--patience", type=int, default=3)
    args = p.parse_args()
    cfg, task, out = C.prepare_run(args, "cnn_ae")
    dev = C.get_device()
    bf16 = not args.no_bf16
    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    val_segs = C.validation_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    C.save_manifest(out / "manifest.json", train=train_segs, val=val_segs)
    x_va, _ = images(val_segs, dev, num_workers=args.num_workers)
    model = FarinaCNNAE().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, eps=1e-7)  # Keras defaults
    hist = C.History(["total_loss"], out, "CNN autoencoder (Farina et al.)", batch_size=1024)
    best, since = float("inf"), 0
    step = 0
    t0 = time.time()
    if args.eval_only:   # re-evaluate the saved final model, no training
        model.load_state_dict(torch.load(out / "last_model.pt", map_location=dev))
    else:
        stream = image_stream(train_segs, dev, 1024, num_workers=args.num_workers, seed=args.seed)
        epoch_steps = C.paper_epoch_steps(100_000, 1024)
        total_steps = C.budget_steps(args, 1024)
        stop_state, stop_epoch = None, None
        for epoch in range(math.ceil(total_steps / epoch_steps)):
            model.train()
            for _ in range(min(epoch_steps, total_steps - step)):
                xb = next(stream)
                with C.autocast(dev, bf16):
                    loss = (model(xb) - xb).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                hist.log_train({"total_loss": loss.item()})
                step += 1
            hist.flush_train()
            model.eval()
            with C.autocast(dev, bf16):
                vl = float(batched(model.score, x_va).mean())
            hist.log_val({"total_loss": vl}, step)
            hist.plot()
            print(f"[cnn_ae] epoch {epoch} train {hist.train['total_loss'][-1]:.4e} val {vl:.4e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if vl < best - 0.0:
                best, since = vl, 0
            elif stop_state is None:
                since += 1
                if since >= args.patience:   # where Keras EarlyStopping would stop
                    stop_epoch = epoch
                    stop_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if step >= total_steps:
                break
        torch.save(model.state_dict(), out / "last_model.pt")
        if stop_state is not None:
            torch.save(stop_state, out / "early_stop_model.pt")
        print(f"[cnn_ae] {step} steps x 1024 jets; early stopping point: "
              f"{'epoch %d' % stop_epoch if stop_epoch is not None else 'not reached'} "
              f"(reference only); scoring the final weights (best val {best:.4e})", flush=True)
        C.write_json(out / "history.json", hist.to_dict())
    x_te, labels = images(C.test_segments(cfg), dev, num_workers=args.num_workers)
    model.eval()
    with torch.no_grad():
        scores = {"mse": batched(model.score, x_te)}   # fp32 at test time (training: bf16)
    C.finalize(out, task, scores, labels)


if __name__ == "__main__":
    main()
