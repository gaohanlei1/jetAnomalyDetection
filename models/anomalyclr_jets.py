"""AnomalyCLR adapted from LHC events to jet constituents.

Source: https://github.com/bmdillon/AnomalyCLR (ContrastiveLosses.py,
EventLevelAnomalyAugmentations.py, TransformerEncoder.py)
Paper : B. M. Dillon, L. Favaro, F. Feiden, T. Modak, T. Plehn,
        "Anomalies, Representations, and Self-Supervision",
        SciPost Phys. Core 7, 056 (2024), arXiv:2301.04660.

Identical to the official code / paper (Table 1)
------------------------------------------------
* Transformer: the same class as JetCLR (TransformerEncoder.py is the JetCLR
  transformer), model_dim = feed-forward = output_dim = 160, 4 heads,
  4 layers, 2 head layers, dropout 0.1, continuous (IR-safe) mask.
* Losses ``clr_loss``, ``anomclr_loss`` (Eq. 4) and ``anomclr_plus_loss``
  (Eq. 5) copied from ContrastiveLosses.py; default AnomCLR+ (best in Table 2).
* Optimiser Adam(lr 5e-5), batch 128, 300 epochs.
* Downstream score: an MLP autoencoder on the 160-d representation h
  (encoder 256-128-64-32-16, 5-d bottleneck, mirrored decoder, LeakyReLU,
  MSE, Adam lr 1e-3, 100 epochs, batch 4096); score = reconstruction MSE.

Adaptation to jets (the paper only defines EVENT-level augmentations)
---------------------------------------------------------------------
Inputs per constituent: (pT / <pT>, eta, phi) plus the five PID one-hots,
which play the role of AnomalyCLR's object-type one-hot. <pT> is the mean
constituent pT of the background training jets (paper Sec. 4: pT divided by
the mean object pT of the background, so inputs are O(1)); it is estimated
once from the training pool (``mean_constituent_pt``). eta and phi are not
rescaled (the paper's eta/4, phi/pi refer to full-detector ranges; a jet
spans |deta|, |dphi| < 0.8).
x_i is the un-augmented (centred) jet, as in the official loss comments.
Physical augmentations for x_j (all applied):
  * rotation of the jet about its pT centroid by U[0, 2pi)  (event phi rotation),
  * eta-phi smearing ~ N(0, 0.1 GeV / pT)  (JetCLR soft smearing),
  * energy smearing: the official jet-object formula
    sigma = sqrt(0.052 pT^2 + 1.502 pT) applied to the summed NEUTRAL pT, all
    neutrals scaled by the common factor (per-constituent use would smear by
    ~65% and drop ~7% of neutrals; charged constituents are tracker-measured).
Anomalous augmentation for x_k: one of the three, chosen uniformly per jet,
as in the paper (Sec. 4 and 6.1, "we have used them all"; the released
``neg_augs`` defaults to shporm=False, i.e. without the pT shift, which the
paper's Fig. 2 shows to be the most useful augmentation):
  * m(x)  "add objects": n_new ~ U{0..nc-n} constituents at uniform random
    (eta, phi) inside the R = 0.8 cone, pT = 1 GeV + (max pT - 1 GeV) * U,
    random hadron/photon PID (total pT grows, like the event version), then
    eta-phi smeared (add_objects_wsmear),
  * m~(x) "add objects, constant pT": n_add drawn as in the released
    collinear_fill_jets_v2, n_add ~ U{0..floor((sum pT - pT_lead)/pT_min - n)}
    capped at n (the released code's intended nc - n cap is passed as the
    ``out`` argument of np.minimum and never applied), then truncated to the
    free slots; collinear copies of random constituents; the jet pT is
    redistributed with Dirichlet weights over all constituents (pT floor
    1 GeV) and eta-phi smeared (port of collinear_fill_jets_v2 + etaphi_smear),
  * spT(x) "shift pT": all constituent pT scaled by 1 + 4U (factor in [1, 5]).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.jetclr_official import JetCLRConfig, JetCLRTransformer, distort_jets

ANOMCLR_DATASET_FEATURES = [
    "part_pt_abs", "part_deta", "part_dphi",
    "part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton",
    "part_isElectron", "part_isMuon",
]


def anomalyclr_config() -> JetCLRConfig:
    return JetCLRConfig(nconstit=50, model_dim=160, output_dim=160, n_heads=4,
                        dim_feedforward=160, n_layers=4, n_head_layers=2, dropout=0.1,
                        temperature=0.1, learning_rate=5e-5, batch_size=128, n_epochs=300,
                        paper_train_size=100_000, cmask=True, input_dim=8)


# ---------------------------- losses (official) ---------------------------

def _negatives_mask(batch_size: int, device) -> torch.Tensor:
    n = 2 * batch_size
    eye = torch.eye(n, dtype=torch.bool, device=device)
    off = torch.zeros(n, n, dtype=torch.bool, device=device)
    idx = torch.arange(batch_size, device=device)
    off[idx, idx + batch_size] = True
    off[idx + batch_size, idx] = True
    return ~(eye | off)


def anomclr_loss(x_i, x_j, x_k, temperature):
    x_i, x_j, x_k = x_i.float(), x_j.float(), x_k.float()
    b = x_i.shape[0]
    z_i, z_j, z_k = (F.normalize(t, dim=1) for t in (x_i, x_j, x_k))
    z = torch.cat([z_i, z_j])
    sim = z @ z.T
    positives = torch.cat([torch.diag(sim, b), torch.diag(sim, -b)])
    zn = torch.cat([z_i, z_k])
    simn = zn @ zn.T
    positives_n = torch.cat([torch.diag(simn, b), torch.diag(simn, -b)])
    neg = _negatives_mask(b, x_i.device)
    log_den = torch.logsumexp((sim / temperature).masked_fill(~neg, float("-inf")), dim=1)
    return (log_den - (positives - positives_n) / temperature).mean()


def anomclr_plus_loss(x_i, x_j, x_k, temperature):
    x_i, x_j, x_k = x_i.float(), x_j.float(), x_k.float()
    b = x_i.shape[0]
    z_i, z_j, z_k = (F.normalize(t, dim=1) for t in (x_i, x_j, x_k))
    pos = (z_i * z_j).sum(1)
    pos_n = (z_i * z_k).sum(1)
    # official: mean over the 2B ordered pairs of -(pos - pos_n)/T (symmetric)
    return (-(pos - pos_n) / temperature).mean()


# ------------------------------ augmentations -----------------------------
# x: (B, N, 8) = (pT GeV, eta, phi, 5 PID), already centred, padding = 0.

def _valid(x):
    return x[..., 0] > 0


def rotate_about_centroid(x):
    angle = torch.rand(x.shape[0], device=x.device) * 2 * math.pi
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    eta, phi = x[..., 1], x[..., 2]
    out = x.clone()
    out[..., 1] = c * eta - s * phi
    out[..., 2] = s * eta + c * phi
    return out


def energy_smear_neutrals(x):
    """Calorimeter (neutral) energy smearing.

    The official ``energy_smear_jets`` smears each jet OBJECT with
    sigma = sqrt(0.052 pT^2 + 1.502 pT). Applied per constituent this gives
    ~65% relative smearing and drops ~7% of neutrals, so here the formula is
    applied to the jet's summed neutral pT and all neutral constituents are
    scaled by the common factor (no constituent is dropped; charged,
    tracker-measured constituents are untouched)."""
    valid = _valid(x)
    neutral = valid & ((x[..., 4] > 0) | (x[..., 5] > 0))
    pt = x[..., 0]
    pt_n = (pt * neutral).sum(1, keepdim=True)
    sigma = torch.sqrt(0.052 * pt_n ** 2 + 1.502 * pt_n)
    new = (pt_n + sigma * torch.randn_like(pt_n)).clamp_min(0)
    factor = torch.where(pt_n > 0, new / pt_n.clamp_min(1e-12), torch.ones_like(pt_n))
    out = x.clone()
    out[..., 0] = torch.where(neutral, pt * factor, pt)
    gone = neutral & (out[..., 0] <= 0)        # only if the factor hit exactly 0
    out[gone] = 0
    return out


def physical_augment(x):
    x = rotate_about_centroid(x)
    k = distort_jets(x[..., :3])
    x = torch.cat([k, x[..., 3:]], dim=-1) * _valid(x)[..., None]
    return energy_smear_neutrals(x)


def _append_slots(x, new, new_valid):
    """Write ``new`` (B, M, F) rows into the first free slots of x."""
    b, nc, f = x.shape
    n = _valid(x).sum(1)
    j = torch.arange(new.shape[1], device=x.device)[None]
    dst = n[:, None] + j
    ok = new_valid & (dst < nc)
    out = x.clone()
    bi = torch.arange(b, device=x.device)[:, None].expand_as(dst)
    out[bi[ok], dst[ok]] = new[ok]
    return out


def add_objects(x, pt_min: float = 1.0, radius: float = 0.8):
    b, nc, _ = x.shape
    n = _valid(x).sum(1)
    n_new = (torch.rand(b, device=x.device) * (nc - n + 1).float()).floor().long()
    m = nc
    j = torch.arange(m, device=x.device)[None]
    new_valid = j < n_new[:, None]
    maxpt = x[..., 0].amax(1, keepdim=True)
    pt = pt_min + (maxpt - pt_min).clamp_min(0) * torch.rand(b, m, device=x.device)
    r = radius * torch.sqrt(torch.rand(b, m, device=x.device))
    th = 2 * math.pi * torch.rand(b, m, device=x.device)
    pid = F.one_hot(torch.randint(0, 3, (b, m), device=x.device), 5).float()
    new = torch.cat([pt[..., None], (r * torch.cos(th))[..., None], (r * torch.sin(th))[..., None], pid], -1)
    out = _append_slots(x, new, new_valid)
    # official add_objects_wsmear: eta-phi smear after adding objects
    v = _valid(out)
    return torch.cat([distort_jets(out[..., :3]), out[..., 3:]], -1) * v[..., None]


def add_objects_constant_pt(x, pt_min: float = 1.0):
    b, nc, f = x.shape
    valid = _valid(x)
    n = valid.sum(1)
    total = x[..., 0].sum(1)
    pt_lead = x[..., 0].amax(1)
    hi = ((total - pt_lead) / pt_min - n.float()).floor().clamp_min(0)
    n_add = (torch.rand(b, device=x.device) * (hi + 1)).floor().long()
    n_add = torch.minimum(n_add, n)          # free-slot truncation in _append_slots
    # collinear copies of random existing constituents
    scores = torch.rand(b, nc, device=x.device).masked_fill(~valid, 2.0)
    src_idx = scores.argsort(1)[:, :nc]
    src = torch.gather(x, 1, src_idx[..., None].expand(-1, -1, f))
    j = torch.arange(nc, device=x.device)[None]
    new_valid = j < n_add[:, None]
    out = _append_slots(x, src, new_valid)
    v2 = _valid(out)
    # redistribute the original total pT with Dirichlet(1) weights and a floor
    g = torch.distributions.Gamma(torch.ones(b, nc, device=x.device), 1.0).sample() * v2
    w = g / g.sum(1, keepdim=True).clamp_min(1e-12)
    k = v2.sum(1, keepdim=True).float()
    avail = (total[:, None] - pt_min * k).clamp_min(0)
    out[..., 0] = (pt_min + avail * w) * v2
    k3 = distort_jets(out[..., :3])
    return torch.cat([k3, out[..., 3:]], -1) * v2[..., None]


def shift_pt(x):
    factor = 1.0 + 4.0 * torch.rand(x.shape[0], 1, device=x.device)
    out = x.clone()
    out[..., 0] = out[..., 0] * factor
    return out


def anomalous_augment(x, include_shift_pt: bool = True):
    """Paper: m, m~ or spT, uniformly per jet (``include_shift_pt=False``
    reproduces the released ``neg_augs`` default shporm=False)."""
    outs = [add_objects(x), add_objects_constant_pt(x)] + ([shift_pt(x)] if include_shift_pt else [])
    choice = torch.randint(0, len(outs), (x.shape[0],), device=x.device)
    sel = torch.stack(outs, 0)[choice, torch.arange(x.shape[0], device=x.device)]
    return sel


@torch.no_grad()
def mean_constituent_pt(loader, nconstit: int, n_batches: int = 200) -> float:
    """Mean pT of the (leading ``nconstit``) constituents of background
    training jets, used as the AnomalyCLR pT scale."""
    from models.jetclr_official import prepare_jets
    tot, cnt = 0.0, 0
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        x = prepare_jets(batch["x"], batch["mask"], nconstit)
        v = x[..., 0] > 0
        tot += float(x[..., 0][v].sum())
        cnt += int(v.sum())
    return tot / max(cnt, 1)


def to_model_input(x, cfg: JetCLRConfig):
    out = x.clone()
    out[..., 0] = out[..., 0] / cfg.pt_scale
    return out


def rep_autoencoder_config(input_dim: int = 160):
    from models.normalized_autoencoder import NormalizedAutoencoderConfig

    return NormalizedAutoencoderConfig(input_dim=input_dim, hidden_dims=(256, 128, 64, 32, 16),
                                       bottleneck_dim=5, activation="leaky_relu_default",
                                       output_activation="identity")
