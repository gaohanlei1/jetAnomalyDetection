"""AnomalyCLR (adapted to jets) + representation autoencoder.

Paper defaults (arXiv:2301.04660, Table 1): Adam 5e-5, batch 128, 300 epochs,
AnomCLR+ loss; the CLR training-set size is not stated, the JetCLR value
(100k) is used. Representation AE: 256-128-64-32-16 / 5, LeakyReLU, MSE,
Adam 1e-3, 100 epochs, batch 4096 on 1e6 background representations.
Scores: AE reconstruction MSE (paper) + shared kNN / Mahalanobis.
Benchmark: one pass over the common 10M-jet pool (78,125 steps at batch 128)
with the paper optimiser and constant LR.
"""
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from benchmark import common as C
from models.anomalyclr_jets import (ANOMCLR_DATASET_FEATURES, anomalous_augment, anomalyclr_config,
                                    anomclr_loss, anomclr_plus_loss, physical_augment,
                                    mean_constituent_pt, rep_autoencoder_config, to_model_input)
from models.jetclr_official import JetCLRTransformer, prepare_jets
from models.normalized_autoencoder import NormalizedAutoencoder


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--loss", choices=["anomclr", "anomclr_plus"], default="anomclr_plus")
    p.add_argument("--ae-train-events", type=int, default=1_000_000)
    p.add_argument("--ae-epochs", type=int, default=100)
    args = p.parse_args()
    cfg_m = anomalyclr_config()
    cfg, task, out = C.prepare_run(args, "anomalyclr")
    dev = C.get_device()
    bf16 = not args.no_bf16
    n_total = cfg.n_train + C.num_injected(cfg.n_train, args.contamination_fraction)
    # one pass over the 10M pool at the paper batch size; constant LR (paper)
    steps_per_epoch = C.paper_epoch_steps(cfg_m.paper_train_size, cfg_m.batch_size)
    total_steps = C.budget_steps(args, cfg_m.batch_size)
    epochs = total_steps / steps_per_epoch
    lossf = anomclr_plus_loss if args.loss == "anomclr_plus" else anomclr_loss

    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    val_segs = C.validation_segments(cfg, task, n_events=min(cfg.n_val, 20_000))
    C.save_manifest(out / "manifest.json", train=train_segs, val=val_segs)
    loader = C.make_loader(train_segs, ANOMCLR_DATASET_FEATURES, cfg_m.batch_size, shuffle=True,
                           infinite=True, num_workers=args.num_workers, seed=args.seed, drop_last=True)
    val_batches = C.cached_batches(C.make_loader(val_segs, ANOMCLR_DATASET_FEATURES, cfg_m.batch_size,
                                                 shuffle=False, num_workers=2, drop_last=True))
    # paper Sec. 4: pT divided by the mean constituent pT of the background
    if args.eval_only:   # re-evaluate the saved final model, no training
        cfg_m.pt_scale = float(C.read_json(out / "pt_scale.json")["pt_scale"])
    else:
        cfg_m.pt_scale = mean_constituent_pt(
            C.make_loader(train_segs, ANOMCLR_DATASET_FEATURES, 128, shuffle=True, num_workers=2,
                          seed=args.seed + 7),   # shuffled: the pool may be class-ordered
            cfg_m.nconstit)
        print(f"[anomclr] pT scale = mean background constituent pT = {cfg_m.pt_scale:.3f} GeV", flush=True)
        C.write_json(out / "pt_scale.json", {"pt_scale": cfg_m.pt_scale})
    model = JetCLRTransformer(cfg_m).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_m.learning_rate)
    hist = C.History(["total_loss"], out, f"AnomalyCLR-jets ({args.loss})", batch_size=cfg_m.batch_size)

    if args.eval_only:   # re-evaluate the saved final model, no training
        model.load_state_dict(torch.load(out / "last_model.pt", map_location=dev))
    else:
        def views(batch):
            x = prepare_jets(batch["x"], batch["mask"], cfg_m.nconstit)
            x_i = x
            x_j = physical_augment(x)
            x_k = anomalous_augment(x)
            return [to_model_input(v, cfg_m) for v in (x_i, x_j, x_k)]

        def step_loss(batch):
            x_i, x_j, x_k = views(batch)
            with C.autocast(dev, bf16):
                z = model(torch.cat([x_i, x_j, x_k]))
            z_i, z_j, z_k = z.chunk(3)
            return lossf(z_i, z_j, z_k, cfg_m.temperature)

        it = C.infinite_batches(loader)
        log_every = max(1, min(steps_per_epoch, 2000))
        t0 = time.time()
        for step in range(1, total_steps + 1):
            model.train()
            loss = step_loss(C.to_device(next(it), dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            hist.log_train({"total_loss": loss.item()})
            if step % log_every == 0 or step == total_steps:
                hist.flush_train()
                model.eval()
                with torch.no_grad():
                    vl = float(np.mean([step_loss(C.to_device(b, dev)).item() for b in val_batches]))
                hist.log_val({"total_loss": vl}, step)
                hist.plot()
                print(f"[anomclr] step {step}/{total_steps} train {hist.train['total_loss'][-1]:.4f} "
                      f"val {vl:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save(model.state_dict(), out / "last_model.pt")
        C.write_json(out / "history.json", hist.to_dict())
    model.eval()

    @torch.no_grad()
    def encode(batch):
        x = to_model_input(prepare_jets(batch["x"], batch["mask"], cfg_m.nconstit), cfg_m)
        return model.encode(x).float()   # fp32 at test time (training: bf16 autocast)

    # ---- representation autoencoder (paper's anomaly score) ----
    if args.eval_only:   # re-evaluate the saved final model, no training
        ae = NormalizedAutoencoder(rep_autoencoder_config(cfg_m.model_dim)).to(dev)
        ae.load_state_dict(torch.load(out / "rep_ae.pt", map_location=dev))
    else:
        ae_n = min(args.ae_train_events, cfg.n_train)
        ae_segs = C.contaminated_pool(cfg, task, args, ae_n)
        reps = C.collect(C.make_loader(ae_segs, ANOMCLR_DATASET_FEATURES, args.eval_batch_size,
                                       shuffle=False, num_workers=args.num_workers), lambda b: {"r": encode(b)},
                         dev)["r"]
        ae = NormalizedAutoencoder(rep_autoencoder_config(reps.shape[1])).to(dev)
        ae_opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
        r = torch.as_tensor(reps, device=dev)
        for ep in range(args.ae_epochs):
            perm = torch.randperm(len(r), device=dev)
            tot = 0.0
            for i in range(0, len(r), 4096):
                xb = r[perm[i:i + 4096]]
                with C.autocast(dev, bf16):
                    rec = ae(xb)
                l = (rec.float() - xb).pow(2).mean()
                ae_opt.zero_grad(set_to_none=True)
                l.backward()
                ae_opt.step()
                tot += l.item() * len(xb)
            if ep % 10 == 0 or ep == args.ae_epochs - 1:
                print(f"[anomclr-ae] epoch {ep} mse {tot/len(r):.5g}", flush=True)
        torch.save(ae.state_dict(), out / "rep_ae.pt")
    ae.eval()

    def ae_scores(test_reps):
        with torch.no_grad():
            t = torch.as_tensor(test_reps, device=dev)
            return {"rep_ae_mse": torch.cat([ae.mse_per_sample(t[i:i + 65536]).float()
                                             for i in range(0, len(t), 65536)]).cpu().numpy()}

    C.post_training_eval(encode, ANOMCLR_DATASET_FEATURES, cfg, task, out, dev, args,
                         extra_scores=ae_scores)


if __name__ == "__main__":
    main()
