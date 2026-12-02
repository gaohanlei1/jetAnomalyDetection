"""Normalized Autoencoder on jet images (Dillon et al., arXiv:2206.14225).

Paper Table 1: AE pre-training lr 1e-3, 15k iterations, batch 2048 (grad clip
0.1 as in the released trainer); NAE lr 1e-5, 40k iterations, batch 128;
no early stopping here (both phases run their full iteration budget); the
sampler follows the released pretrained jet config (see models/jet_image_models.py);
100k training jets, Gaussian filter sigma = 1. Score = energy (pixel MSE).

Precision: everything runs in fp32 (AE pre-training too: under bf16 the
encoder output, whose per-jet variation is ~1e-4 of its norm early in
training, can stay collapsed; ``--ae-bf16`` restores bf16). The NAE phase (energy,
Langevin chains, MH acceptance) is fp32 because the energies are O(1e-4)
and the sampler differences would be lost in bf16.

Model selection without signal labels: the paper keeps "the iteration with
the loss closest to zero and with stable positive and negative energies";
checkpoints are taken every 2k iterations and the one with the smallest
|<E+> - <E->| on the validation set among those with finite energies is used.
(The released trainer selects with signal AUCs, which would leak labels.)
Benchmark: one pass over the common 10M-jet pool (images built on the fly),
split between the AE and NAE phases in the paper's jet proportion
(85.7% / 14.3%, disjoint consecutive jets): 66,964 AE iterations and 11,160
NAE iterations, both at batch 128.

AE batch 128 instead of the paper's 2048: the AE first sits on a collapsed
plateau (constant encoder output, reconstruction ~ the mean image, val E ~2.7e-5)
and escapes only after ~4-5k steps. At batch 2048 the budget gives just 4,185
steps; in the full qcd test the AE never escaped, E- stayed ~7e-11 and the energy
AUC stayed inverted (0.24). At batch 128 it escapes at ~4.7k steps (val E
1.3e-6) and the NAE phase gives AUC 0.80 (runs/nae_test/).
"""
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from benchmark import common as C
from benchmark.image_data import batched, image_stream, images, take_cat
from models.jet_image_models import NAE, NAEConfig

# Abort instead of training on if more than this fraction of a phase's steps is skipped.
MAX_SKIP_FRACTION = 0.01


def guarded_step(opt, model, loss, clip=None) -> bool:
    """Backward + step, skipping the update when the loss or the gradient norm is
    not finite (one NaN batch would otherwise reach every weight through Adam; the
    gradient clip does not help, since clipping a NaN norm gives NaN). Returns
    whether the step was taken."""
    opt.zero_grad(set_to_none=True)
    if not torch.isfinite(loss):
        return False
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
    if not torch.isfinite(norm):
        opt.zero_grad(set_to_none=True)
        return False
    opt.step()
    return True


def check_skips(phase: str, skipped: int, total: int) -> None:
    if skipped:
        print(f"[nae] WARNING {phase}: skipped {skipped}/{total} non-finite steps", flush=True)
    if skipped > MAX_SKIP_FRACTION * total:
        raise RuntimeError(f"{phase}: {skipped}/{total} steps were non-finite; training diverged.")


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--checkpoint-every", type=int, default=None,
                   help="Default: NAE iterations / 20 (paper: every 2k of 40k).")
    p.add_argument("--ae-batch-size", type=int, default=128,
                   help="AE pre-training batch (default 128; paper 2048, which leaves the AE collapsed "
                        "within this budget). The AE jet budget is unchanged; steps = AE jets // batch. "
                        "Must be a multiple of the NAE batch (128).")
    p.add_argument("--ae-bf16", action="store_true",
                   help="Run AE pre-training under bf16 autocast (default fp32, as the official code).")
    args = p.parse_args()
    cfg_m = NAEConfig()
    cfg, task, out = C.prepare_run(args, "nae")
    dev = C.get_device()
    bf16 = not args.no_bf16
    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    val_segs = C.validation_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed,
                                     n_events=min(cfg.n_val, 20_000))
    C.save_manifest(out / "manifest.json", train=train_segs, val=val_segs)
    # ONE shuffled pass over the 10M pool shared by both phases (disjoint jets);
    # base batch = NAE batch 128, AE steps concatenate 16 of them (2048).
    stream = image_stream(train_segs, dev, cfg_m.nae_batch_size, sigma=1.0,
                          num_workers=args.num_workers, seed=args.seed)
    ae_bs = args.ae_batch_size
    assert ae_bs % cfg_m.nae_batch_size == 0
    ae_chunks = ae_bs // cfg_m.nae_batch_size
    x_va, _ = images(val_segs, dev, sigma=1.0, num_workers=args.num_workers)
    model = NAE(cfg_m).to(dev)
    keys = ["total_loss", "pos_energy", "neg_energy"]
    hist = C.History(keys, out, "Normalized autoencoder (Dillon et al.)",
                     batch_size=ae_bs, stage="AE pre-training")

    # ---------------- AE pre-training ----------------
    # Common 10M-jet single pass split between the two phases in the paper's
    # proportion of jets (AE 15k x 2048 : NAE 40k x 128), at the paper batches.
    ae_jets = cfg_m.ae_iterations * cfg_m.ae_batch_size
    nae_jets = cfg_m.nae_iterations * cfg_m.nae_batch_size
    ae_share = ae_jets / (ae_jets + nae_jets)
    ae_iters = C.budget_steps(args, ae_bs, ae_share)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_m.ae_lr)
    step, t0 = 0, time.time()
    skipped = {"AE pre-training": 0, "NAE": 0}
    while step < ae_iters:
        model.train()
        for xb in iter(lambda: take_cat(stream, ae_chunks), None):
            with C.autocast(dev, bf16 and args.ae_bf16):
                recon = model.decoder(model.encode(xb))
            loss = (recon.float() - xb).pow(2).flatten(1).mean(1).mean() + model.regulariser()
            if not guarded_step(opt, model, loss, cfg_m.ae_clip_grad):
                skipped["AE pre-training"] += 1
                check_skips("AE pre-training", skipped["AE pre-training"], ae_iters)
            hist.log_train({"total_loss": loss.item()})
            step += 1
            if step % 500 == 0 or step == ae_iters:
                hist.flush_train()
                model.eval()
                vl = float(batched(model.energy, x_va).mean())
                hist.log_val({"total_loss": vl, "pos_energy": vl}, step)
                hist.plot()
                print(f"[nae-ae] it {step}/{ae_iters} val E {vl:.4e} ({time.time()-t0:.0f}s)", flush=True)
                model.train()
            if step >= ae_iters:
                break
    check_skips("AE pre-training", skipped["AE pre-training"], ae_iters)
    torch.save(model.state_dict(), out / "ae_pretrained.pt")

    # ---------------- NAE training (fp32) ----------------
    hist.set_stage("NAE", cfg_m.nae_batch_size)
    nae_iters = C.budget_steps(args, cfg_m.nae_batch_size, 1.0 - ae_share)
    ckpt_every = args.checkpoint_every or max(1, nae_iters // 20)
    opt = torch.optim.Adam(model.parameters(), lr=cfg_m.nae_lr)
    step = 0
    candidates = []
    while step < nae_iters:
        for xb in iter(lambda: next(stream), None):
            model.train()
            loss, pos_e, neg_e = model.nae_loss(xb)
            if not guarded_step(opt, model, loss):
                skipped["NAE"] += 1
                check_skips("NAE", skipped["NAE"], nae_iters)
            hist.log_train({"total_loss": loss.item(), "pos_energy": pos_e.mean().item(),
                            "neg_energy": neg_e.mean().item()})
            step += 1
            if step % ckpt_every == 0 or step == nae_iters:
                hist.flush_train()
                model.eval()
                vpos = float(batched(model.energy, x_va).mean())
                xn = model.sample(1024, dev)
                vneg = float(model.energy(xn).mean().detach())
                gap = abs(vpos - vneg)
                hist.log_val({"total_loss": vpos - vneg, "pos_energy": vpos, "neg_energy": vneg}, step)
                hist.plot()
                path = out / f"nae_iter{step}.pt"
                torch.save(model.state_dict(), path)
                if np.isfinite(vpos) and np.isfinite(vneg):
                    candidates.append((gap, step, str(path)))
                print(f"[nae] it {step}/{nae_iters} E+ {vpos:.4e} E- {vneg:.4e} |gap| {gap:.3e}"
                      f" ({time.time()-t0:.0f}s)", flush=True)
            if step >= nae_iters:
                break
    check_skips("NAE", skipped["NAE"], nae_iters)
    C.write_json(out / "history.json", hist.to_dict())
    model.eval()
    x_te, labels = images(C.test_segments(cfg), dev, sigma=1.0, num_workers=args.num_workers)
    scores = {"energy_final": batched(model.energy, x_te)}   # last iterate, no selection
    if candidates:
        gap, best_step, path = min(candidates)
        model.load_state_dict(torch.load(path, map_location=dev))
        print(f"[nae] selected iteration {best_step} (|E+ - E-| = {gap:.3e})")
    else:
        best_step = None
    model.eval()
    scores["energy"] = batched(model.energy, x_te)
    ae = NAE(cfg_m).to(dev)
    ae.load_state_dict(torch.load(out / "ae_pretrained.pt", map_location=dev))
    ae.eval()
    scores["ae_pretrain_energy"] = batched(ae.energy, x_te)
    C.finalize(out, task, scores, labels, extra={"selected_iteration": best_step,
                                                     "skipped_nonfinite_steps": skipped})


if __name__ == "__main__":
    main()
