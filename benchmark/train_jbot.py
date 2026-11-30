"""jBOT (PyTorch port of the official recipe); scores = kNN / Mahalanobis on CLS.

Notebook AD recipe (cell 36): 60 epochs, batch 1024, AdamW(lr = 5e-4 *
1024/256, wd 1e-4), 10 warm-up epochs, EMA 0.996 (cosine to 1), jBOT-S
d=32 / 4 heads / 2 layers / d_proj=16, 30 particles, Keras initialisation.
Benchmark: one pass over the common 10M-jet pool (9,765 steps at batch
1024); the 60-epoch schedule (10 warm-up epochs, EMA cosine) is compressed
proportionally into those steps. The projection heads, the distillation
losses and the centres run in fp32 (teacher temperature 0.04 amplifies
bf16 rounding); the backbones run under bf16 autocast.
"""
import math
import time
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import copy
import numpy as np
import torch

from benchmark import common as C
from models.jbot import (JBOT_DATASET_FEATURES, JBOTBackbone, JBOTConfig, ProjHead, augment,
                         jbot_loss, keras_init, koleo_loss, prepare_jets, pt_ratio_masks)


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--model-size", choices=["base", "small"], default="small",
                   help="small = jBOT-S (paper AD recipe); base = 64/6/4/32.")
    p.add_argument("--split-mode", choices=["official", "paper"], default="official")
    args = p.parse_args()
    cfg_m = JBOTConfig()
    if args.model_size == "base":
        cfg_m.d_model, cfg_m.n_heads, cfg_m.n_layers, cfg_m.d_proj = 64, 6, 4, 32
    cfg, task, out = C.prepare_run(args, "jbot")
    dev = C.get_device()
    bf16 = not args.no_bf16
    # Common jet budget at the paper batch (1024). The AD schedule (60 epochs,
    # 10 warm-up epochs, epoch-wise EMA cosine) is kept in shape: one
    # "schedule epoch" = total_steps / 60 steps.
    epochs = cfg_m.epochs
    total_steps = C.budget_steps(args, cfg_m.batch_size)
    steps_per_epoch = max(1, total_steps // epochs)
    base_lr = cfg_m.base_lr_per_256 * cfg_m.batch_size / 256

    train_segs = C.training_segments(cfg, task, args.contamination_label,
                                     args.contamination_fraction, args.injection_seed)
    C.save_manifest(out / "manifest.json", train=train_segs)
    loader = C.make_loader(train_segs, JBOT_DATASET_FEATURES, cfg_m.batch_size, shuffle=True,
                           infinite=True, num_workers=args.num_workers, seed=args.seed)

    student = JBOTBackbone(cfg_m).to(dev)
    keras_init(student)
    teacher = copy.deepcopy(student).requires_grad_(False)
    head_s = ProjHead(cfg_m.d_model, cfg_m.d_proj).to(dev)
    keras_init(head_s)
    head_t = copy.deepcopy(head_s).requires_grad_(False)
    mask_token = torch.nn.Parameter(torch.randn(cfg_m.d_model, device=dev) * 0.02)
    params = list(student.parameters()) + list(head_s.parameters()) + [mask_token]
    opt = torch.optim.AdamW(params, lr=base_lr, weight_decay=cfg_m.weight_decay, eps=1e-7)  # Keras eps
    center_cls = torch.zeros(cfg_m.d_proj, device=dev)
    center_patch = torch.zeros(cfg_m.d_proj, device=dev)
    keys = ["total_loss", "loss_cls", "loss_patch", "loss_koleo", "entropy_teacher"]
    hist = C.History(keys, out, "jBOT", batch_size=1024)
    teacher.eval()
    head_t.eval()

    if args.eval_only:   # re-evaluate the saved final model, no training
        student.load_state_dict(torch.load(out / "last_model.pt", map_location=dev)["student"])
    else:
        it = C.infinite_batches(loader)
        t0 = time.time()
        for step in range(1, total_steps + 1):
            epoch = min((step - 1) // steps_per_epoch, epochs - 1)
            lr = base_lr * (epoch + 1) / cfg_m.warmup_epochs if epoch < cfg_m.warmup_epochs else base_lr
            for g in opt.param_groups:
                g["lr"] = lr
            tau = 1 - (1 - cfg_m.ema_tau) * (1 + math.cos(math.pi * epoch / epochs)) / 2
            student.train()
            head_s.train()
            batch = C.to_device(next(it), dev)
            jets = prepare_jets(batch["x"], cfg_m.n_particles)
            ju, jv = augment(jets, args.split_mode), augment(jets, args.split_mode)
            mu = pt_ratio_masks(ju, cfg_m.mask_prob, cfg_m.mask_ratio_range)
            mv = pt_ratio_masks(jv, cfg_m.mask_prob, cfg_m.mask_ratio_range)
            def student_pass(j, m):
                with C.autocast(dev, bf16):
                    emb = student.token_embedding(j)
                    emb = torch.where(m[..., None], mask_token.to(emb.dtype), emb)
                    cls_raw, patch = student.forward_embedded(emb, j[..., 3] > 0.5)
                cls_raw, patch = cls_raw.float(), patch.float()      # heads in fp32
                return cls_raw, head_s(cls_raw), head_s(patch)
            cu_raw, cu_s, pu_s = student_pass(ju, mu)
            cv_raw, cv_s, pv_s = student_pass(jv, mv)
            with torch.no_grad():
                with C.autocast(dev, bf16):
                    cu_t, pu_t = teacher(ju)
                    cv_t, pv_t = teacher(jv)
                cu_t, pu_t, cv_t, pv_t = (head_t(t.float()) for t in (cu_t, pu_t, cv_t, pv_t))
            l_uv, lc_uv, lp_uv = jbot_loss(cu_s, cv_t, pu_s, pu_t, mu, center_cls, center_patch,
                                           cfg_m.temp_t, cfg_m.temp_s)
            l_vu, lc_vu, lp_vu = jbot_loss(cv_s, cu_t, pv_s, pv_t, mv, center_cls, center_patch,
                                           cfg_m.temp_t, cfg_m.temp_s)
            loss = 0.5 * (l_uv + l_vu)
            lk = koleo_loss(cu_raw) if cfg_m.lambda_koleo > 0 else loss.new_zeros(())
            loss = loss + cfg_m.lambda_koleo * lk
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                for ps, pt in zip(list(student.parameters()) + list(head_s.parameters()),
                                  list(teacher.parameters()) + list(head_t.parameters())):
                    pt.mul_(tau).add_(ps.detach(), alpha=1 - tau)
                zt = torch.cat([cu_t, cv_t]).float()
                prob = torch.softmax((zt - center_cls) / cfg_m.temp_t, -1)
                ent = -(prob * torch.log(prob + 1e-9)).sum(-1).mean()
                b = cfg_m.center_beta
                center_cls.mul_(b).add_((1 - b) * zt.mean(0))
                center_patch.mul_(b).add_((1 - b) * torch.cat([pu_t, pv_t]).float().mean((0, 1)))
            hist.log_train({"total_loss": loss.item(), "loss_cls": 0.5 * (lc_uv + lc_vu).item(),
                            "loss_patch": 0.5 * (lp_uv + lp_vu).item(), "loss_koleo": float(lk),
                            "entropy_teacher": ent.item()})
            if step % steps_per_epoch == 0 or step == total_steps:
                hist.flush_train()
                hist.log_val({k: hist.train[k][-1] for k in keys}, step)  # no labels -> train curve
                hist.plot()
                print(f"[jbot] step {step}/{total_steps} epoch {epoch} lr {lr:.2e} tau {tau:.4f} "
                      f"loss {hist.train['total_loss'][-1]:.4f} ({time.time()-t0:.0f}s)", flush=True)
        torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(),
                    "cfg": vars(cfg_m)}, out / "last_model.pt")
        C.write_json(out / "history.json", hist.to_dict())
    student.eval()

    @torch.no_grad()
    def encode(batch):
        jets = prepare_jets(batch["x"], cfg_m.n_particles)
        cls, _ = student(jets)   # fp32 at test time (training: bf16 autocast)
        return cls.float()

    C.post_training_eval(encode, JBOT_DATASET_FEATURES, cfg, task, out, dev, args)


if __name__ == "__main__":
    main()
