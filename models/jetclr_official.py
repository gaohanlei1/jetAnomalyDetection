"""Faithful PyTorch port of the official JetCLR code.

Source: https://github.com/bmdillon/JetCLR  (scripts/modules/{transformer,
jet_augs,losses}.py, run_dir/extargs.py, scripts/run_jetclr.py)
Paper : B. M. Dillon et al., "Symmetries, Safety, and Self-Supervision",
        SciPost Phys. 12, 188 (2022), arXiv:2108.04253.

What is identical to the official code
--------------------------------------
* Transformer: linear embedding -> nn.TransformerEncoder (post-norm, ReLU,
  dropout 0.1) -> IR-safe "continuous mask" (attention bias 0.5*log pT of the
  key, outputs multiplied by pT) -> sum over constituents = h -> head of
  ``n_head_layers`` (ReLU, Linear) layers = z.
* Default hyper-parameters of ``extargs.py``: nconstit 50, model_dim 1000,
  output_dim 1000, n_heads 4, dim_feedforward 1000, n_layers 4,
  n_head_layers 2, Adam lr 5e-5, batch 128, temperature 0.10,
  rot / ptd (strength 0.1, pT clip 0.1) / trs (width 1.0) / cf all on,
  continuous mask on.
* Per-batch augmentation order of run_jetclr.py: x_i = rotate(x);
  x_j = rotate(x_i); x_j = collinear_fill(collinear_fill(x_j));
  x_j = distort(x_j); x_i, x_j = translate(.); then pT / 600.
* NT-Xent loss of ``losses.contrastive_loss`` (computed in fp32).
* Representation used downstream: h (the summed transformer output), which
  the paper reports to be better than z.

Benchmark-specific choices (documented, not in the official code)
----------------------------------------------------------------
* JetClass inputs: (pT [GeV], part_deta, part_dphi) of the leading 50
  constituents, re-centred on the pT-weighted centroid (the official data
  is pre-centred; rotations are about the origin).
* Test-time representations use the centred, un-augmented jet (the official
  linear-classifier test applies a random translation to evaluation jets).
* Augmentations are vectorised on the GPU instead of per-jet numpy loops; the
  random distributions are the same. One case differs on purpose: for jets
  with fewer than nconstit/2 constituents the official code can split
  zero-padded slots, which leaves zero-pT holes, and its second
  ``collinear_fill_jets`` call then writes daughters at index n + j (n =
  number of non-zero entries) on top of real constituents; on JetClass QCD
  jets this loses up to ~75% of the jet pT. Here the constituents are
  compacted before each pass, so splittings conserve pT exactly, as described
  in the paper.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class JetCLRConfig:
    nconstit: int = 50
    model_dim: int = 1000
    output_dim: int = 1000
    n_heads: int = 4
    dim_feedforward: int = 1000
    n_layers: int = 4
    n_head_layers: int = 2
    dropout: float = 0.1
    temperature: float = 0.10
    learning_rate: float = 5e-5
    batch_size: int = 128
    n_epochs: int = 500
    paper_train_size: int = 100_000
    rot: bool = True
    ptd: bool = True
    ptcm: float = 0.1
    ptst: float = 0.1
    trs: bool = True
    trsw: float = 1.0
    cf: bool = True
    cmask: bool = True
    pt_scale: float = 600.0
    input_dim: int = 3


class JetCLRTransformer(nn.Module):
    """``modules/transformer.py::Transformer`` with batch-first tensors."""

    def __init__(self, cfg: JetCLRConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Linear(cfg.input_dim, cfg.model_dim)
        layer = nn.TransformerEncoderLayer(cfg.model_dim, cfg.n_heads,
                                           dim_feedforward=cfg.dim_feedforward,
                                           dropout=cfg.dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        dims = [cfg.model_dim] + [cfg.output_dim] * cfg.n_head_layers
        self.head_layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, N, input_dim) with x[..., 0] = pT/600 (0 for padding) -> h (B, model_dim)."""
        pt = x[..., 0]
        b, n = pt.shape
        if self.cfg.cmask:
            # make_continuous_mask: 0.5 * log(pT_key), -inf for pT = 0.
            bias = 0.5 * torch.log(pt.float())
            mask = bias[:, None, :].expand(b, n, n).repeat_interleave(self.cfg.n_heads, dim=0)
            # A fully padded row of keys cannot occur (every jet has >= 1 particle).
        else:
            mask = None
        h = self.embedding(x)
        # The native MHA fast path (eval + no_grad, no autocast) returns NaN
        # with this float, non-causal 3-D mask in torch 2.6; force the
        # reference path (bf16 autocast already disables the fast path).
        prev = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        try:
            h = self.transformer(h, mask=mask.to(h.dtype) if mask is not None else None)
        finally:
            torch.backends.mha.set_fastpath_enabled(prev)
        if self.cfg.cmask:
            h = h * pt[..., None].to(h.dtype)
        return h.sum(1)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        for layer in self.head_layers:
            h = layer(F.relu(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def contrastive_loss(x_i: torch.Tensor, x_j: torch.Tensor, temperature: float) -> torch.Tensor:
    """``modules/losses.py::contrastive_loss`` (fp32)."""
    x_i, x_j = x_i.float(), x_j.float()
    batch_size = x_i.shape[0]
    z = torch.cat([F.normalize(x_i, dim=1), F.normalize(x_j, dim=1)], dim=0)
    sim = z @ z.T
    sim_ij = torch.diag(sim, batch_size)
    sim_ji = torch.diag(sim, -batch_size)
    positives = torch.cat([sim_ij, sim_ji], dim=0)
    eye = torch.eye(2 * batch_size, dtype=torch.bool, device=z.device)
    # log( exp(pos/t) / sum_{k != i} exp(sim_ik/t) ), written with logsumexp.
    logits = (sim / temperature).masked_fill(eye, float("-inf"))
    return (torch.logsumexp(logits, dim=1) - positives / temperature).mean()


# ----------------------------------------------------------------------
# Data preparation and augmentations, tensors are (B, N, 3) = (pT, eta, phi)
# ----------------------------------------------------------------------

JETCLR_DATASET_FEATURES = ["part_pt_abs", "part_deta", "part_dphi"]


def prepare_jets(x: torch.Tensor, mask: torch.Tensor, nconstit: int) -> torch.Tensor:
    """Centre (eta, phi) = x[..., 1:3] on the pT-weighted centroid (pT =
    x[..., 0]) and crop to the leading ``nconstit``; other columns are kept."""
    # Move valid constituents to the front (stable => keeps pT order); the
    # shared loader zeroes out-of-cone constituents in place.
    order = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices
    x = torch.gather(x.float(), 1, order[..., None].expand(-1, -1, x.shape[-1]))
    mask = torch.gather(mask, 1, order)
    x = x * mask[..., None]
    pt = x[..., 0]
    w = pt / pt.sum(1, keepdim=True).clamp_min(1e-12)
    centroid = (w[..., None] * x[..., 1:3]).sum(1, keepdim=True)
    x = torch.cat([x[..., :1], (x[..., 1:3] - centroid) * mask[..., None], x[..., 3:]], dim=-1)
    x = x[:, :nconstit]
    if x.shape[1] < nconstit:
        x = F.pad(x, (0, 0, 0, nconstit - x.shape[1]))
    return x


def rotate_jets(x: torch.Tensor) -> torch.Tensor:
    angle = torch.rand(x.shape[0], device=x.device) * 2 * math.pi
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    eta, phi = x[..., 1], x[..., 2]
    return torch.stack([x[..., 0], c * eta - s * phi, s * eta + c * phi], dim=-1)


def translate_jets(x: torch.Tensor, width: float = 1.0) -> torch.Tensor:
    valid = x[..., 0] > 0
    big = torch.finfo(x.dtype).max
    eta, phi = x[..., 1], x[..., 2]

    def _ptp(v):
        vmax = v.masked_fill(~valid, -big).amax(1, keepdim=True)
        vmin = v.masked_fill(~valid, big).amin(1, keepdim=True)
        # np.ptp in the official code also sees the zero padding
        has_pad = (~valid).any(1, keepdim=True)
        vmax = torch.where(has_pad, vmax.clamp_min(0), vmax)
        vmin = torch.where(has_pad, vmin.clamp_max(0), vmin)
        return vmax - vmin, vmin, vmax

    ptp_eta, _, _ = _ptp(eta)
    ptp_phi, min_phi, max_phi = _ptp(phi)
    low_phi = torch.maximum(-width * ptp_phi, -math.pi - min_phi)
    high_phi = torch.minimum(width * ptp_phi, math.pi - max_phi)
    u1 = torch.rand_like(ptp_eta)
    u2 = torch.rand_like(ptp_phi)
    shift_eta = (-width * ptp_eta + 2 * width * ptp_eta * u1) * valid
    shift_phi = (low_phi + (high_phi - low_phi) * u2) * valid
    return torch.stack([x[..., 0], eta + shift_eta, phi + shift_phi], dim=-1)


def distort_jets(x: torch.Tensor, strength: float = 0.1, pt_clip_min: float = 0.1) -> torch.Tensor:
    """Shift eta, phi by N(0, strength / max(pT, pt_clip_min)) (pT in GeV)."""
    valid = (x[..., 0] > 0).to(x.dtype)
    sigma = strength / x[..., 0].clamp_min(pt_clip_min)
    shift = torch.randn_like(x[..., 1:3]) * sigma[..., None] * valid[..., None]
    return torch.cat([x[..., :1], x[..., 1:3] + shift], dim=-1)


def collinear_fill_jets(x: torch.Tensor) -> torch.Tensor:
    """Vectorised ``collinear_fill_jets``: split zs1 = nc - max(n, nc/2)
    randomly chosen constituents among the first max(n, nc/2) slots, each at
    most once, writing the daughters into the slots n, n+1, ..."""
    b, nc, _ = x.shape
    # Compact non-zero constituents to the front first: after one pass on a jet
    # with n < nc/2, zero-pT daughters of zero-padded "mothers" leave holes, and
    # the official second pass (which writes daughters at index n + j with
    # n = count of non-zero pT) then overwrites real constituents.
    order = torch.sort((x[..., 0] <= 0).to(torch.int8), dim=1, stable=True).indices
    x = torch.gather(x, 1, order[..., None].expand(-1, -1, x.shape[-1]))
    x = x * (x[..., :1] > 0)
    pt = x[..., 0]
    n = (pt > 0).sum(1)                                    # nzs
    nzs1 = torch.maximum(n, torch.full_like(n, nc // 2))
    zs1 = nc - nzs1                                         # number of splits
    kmax = nc - nc // 2
    pos = torch.arange(nc, device=x.device)[None].expand(b, nc)
    scores = torch.rand(b, nc, device=x.device).masked_fill(pos >= nzs1[:, None], 2.0)
    els = scores.topk(kmax, dim=1, largest=False).indices  # random subset order
    j = torch.arange(kmax, device=x.device)[None]
    active = j < zs1[:, None]
    r = torch.rand(b, kmax, device=x.device)
    src = torch.gather(x, 1, els[..., None].expand(-1, -1, 3))
    new = x.clone()
    mother_pt = torch.where(active, r * src[..., 0], src[..., 0])
    new.scatter_(1, els[..., None].expand(-1, -1, 1),
                 torch.where(active, mother_pt, src[..., 0])[..., None])
    # Inactive entries only occur when n >= nc/2, where mothers (< n) and
    # daughter slots (>= n) are disjoint; they write their unchanged mother
    # back in place, so no two writes ever target the same slot.
    dst = torch.where(active, n[:, None] + j, els)
    daughters = torch.stack([(1 - r) * src[..., 0], src[..., 1], src[..., 2]], dim=-1)
    current = torch.gather(new, 1, dst[..., None].expand(-1, -1, 3))
    new.scatter_(1, dst[..., None].expand(-1, -1, 3),
                 torch.where(active[..., None], daughters, current))
    return new


def jetclr_views(x: torch.Tensor, cfg: JetCLRConfig) -> Tuple[torch.Tensor, torch.Tensor]:
    """Official run_jetclr.py augmentation sequence; returns model inputs."""
    x_i = rotate_jets(x)
    x_j = x_i.clone()
    if cfg.rot:
        x_j = rotate_jets(x_j)
    if cfg.cf:
        x_j = collinear_fill_jets(collinear_fill_jets(x_j))
    if cfg.ptd:
        x_j = distort_jets(x_j, strength=cfg.ptst, pt_clip_min=cfg.ptcm)
    if cfg.trs:
        x_j = translate_jets(x_j, width=cfg.trsw)
        x_i = translate_jets(x_i, width=cfg.trsw)
    return rescale(x_i, cfg), rescale(x_j, cfg)


def rescale(x: torch.Tensor, cfg: JetCLRConfig) -> torch.Tensor:
    return torch.cat([x[..., :1] / cfg.pt_scale, x[..., 1:]], dim=-1)
