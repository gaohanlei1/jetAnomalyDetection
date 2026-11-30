"""PyTorch port of jBOT (official code is TensorFlow/Keras).

Source: https://github.com/hftsoi/jbot (utils.py, utils_model.py, utils_ad.py,
jbot.ipynb)
Paper : H. F. Tsoi, D. Rankin, "jBOT: Semantic Jet Representation Clustering
        Emerges from Self-Distillation", arXiv:2601.11719.

Identical to the official code
------------------------------
* Backbone: Dense(4 -> d) token embedding, zero-initialised [CLS] token,
  ``n_layers`` post-LN blocks  x = LN(x + Drop(MHA(x)));  x = LN(x + Drop(FFN(x)))
  with Keras MultiHeadAttention semantics (head dim = d // heads, output
  projection to d), FFN Dense(4d, gelu) -> Dense(d), dropout 0.2, LN eps 1e-6,
  no attention mask (padded particles are zero tokens).
* Projection head Dense(8 d_proj, gelu) -> Dense(d_proj) -> L2 normalise,
  shared by CLS and particle tokens; learnable mask token ~ N(0, 0.02).
* Augmentation per view: rotation in (eta, phi) by U(-pi, pi), Gaussian smear
  sigma = 3e-4 / pT_rel, particle splitting with a ~ U(0.3, 0.7). NOTE: in the
  released code the split daughters are appended after the fixed 30-row array
  and truncated away, so effectively min(n_empty, n_valid) random particles
  only get their pT scaled by a; ``augment(split_mode="official")`` (default)
  reproduces that, ``split_mode="paper"`` keeps the daughters. The released
  code also smears the zero-padded slots with sigma = 3e-4/1e-6 = 300 (kept in
  "official" mode, zeroed in "paper" mode).
* pT-ratio masking: r ~ U(0, 0.5) of the jet pT (mask_prob 1), random order,
  closest-to-target count, at least one masked and one unmasked particle.
* Loss: CLS cross-view distillation + masked-particle distillation (iBOT),
  teacher softmax(t - center)/0.04, student log-softmax(s/0.1), centres with
  momentum 0.9, KoLeo regulariser 0.01 on the raw student CLS of view u.
* Teacher EMA with tau(e) = 1 - (1 - 0.996)(1 + cos(pi e / E)) / 2.
* Optimiser AdamW(lr = 5e-4 * batch / 256, weight decay 1e-4), batch 1024,
  10 warm-up epochs (lr * (e+1)/10), constant afterwards. Anomaly-detection
  recipe of the notebook (cell 36, the q/g background pre-training used for
  the paper's AD table): jBOT-S, d_model 32, 4 heads, 2 layers, d_proj 16,
  60 epochs (the 5-class pre-training uses the base model 64/6/4/32 and 80
  epochs; the paper v4 text quotes 100 epochs). 30 particles; representation
  = raw student CLS; anomaly scores kNN / Mahalanobis on the CLS embedding.
* Keras initialisation: glorot_uniform kernels (with Keras' fan computation
  for the MultiHeadAttention einsum kernels) and zero biases
  (``keras_init``); LayerNorm (1, 0); [CLS] zeros; mask token N(0, 0.02).

Benchmark-specific choices
--------------------------
* JetClass inputs (part_deta, part_dphi, pT/jet pT, mask) of the 30 leading
  particles. The JetNet coordinates of the paper are (eta_rel, phi_rel,
  pT_rel, mask); JetClass' part_deta carries an extra sign(jet_eta) parity
  flip, which leaves the distribution symmetric.
* Keras AdamW decays every variable; ``torch.optim.AdamW`` over all
  parameters reproduces that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

JBOT_DATASET_FEATURES = ["part_deta", "part_dphi", "part_ptrel", "part_mask"]


@dataclass
class JBOTConfig:
    n_particles: int = 30
    d_model: int = 32      # jBOT-S (AD recipe); base = 64 / 6 / 4 / 32
    n_heads: int = 4
    n_layers: int = 2
    d_proj: int = 16
    dropout: float = 0.2
    batch_size: int = 1024
    base_lr_per_256: float = 5e-4
    weight_decay: float = 1e-4
    epochs: int = 60       # AD notebook cell 36 (5-class pre-training: 80)
    warmup_epochs: int = 10
    ema_tau: float = 0.996
    mask_prob: float = 1.0
    mask_ratio_range: Tuple[float, float] = (0.0, 0.5)
    center_beta: float = 0.9
    temp_t: float = 0.04
    temp_s: float = 0.1
    lambda_koleo: float = 0.01
    paper_train_size: int = 700_000
    attention_mask: bool = False


class KerasMHA(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.h = n_heads
        self.dk = d_model // n_heads
        inner = self.h * self.dk
        self.q = nn.Linear(d_model, inner)
        self.k = nn.Linear(d_model, inner)
        self.v = nn.Linear(d_model, inner)
        self.o = nn.Linear(inner, d_model)

    def forward(self, x, key_padding_mask=None):
        b, n, _ = x.shape
        q = self.q(x).view(b, n, self.h, self.dk).transpose(1, 2)
        k = self.k(x).view(b, n, self.h, self.dk).transpose(1, 2)
        v = self.v(x).view(b, n, self.h, self.dk).transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = ~key_padding_mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(y.transpose(1, 2).reshape(b, n, self.h * self.dk))


class Block(nn.Module):
    def __init__(self, d: int, h: int, p: float):
        super().__init__()
        self.mha = KerasMHA(d, h)
        self.ln1 = nn.LayerNorm(d, eps=1e-6)
        self.ln2 = nn.LayerNorm(d, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop1 = nn.Dropout(p)
        self.drop2 = nn.Dropout(p)

    def forward(self, x, key_padding_mask=None):
        x = self.ln1(x + self.drop1(self.mha(x, key_padding_mask)))
        return self.ln2(x + self.drop2(self.ffn(x)))


class JBOTBackbone(nn.Module):
    def __init__(self, cfg: JBOTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Linear(4, cfg.d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
        self.blocks = nn.ModuleList(Block(cfg.d_model, cfg.n_heads, cfg.dropout)
                                    for _ in range(cfg.n_layers))

    def forward_embedded(self, emb, valid=None):
        x = torch.cat([self.cls.expand(emb.shape[0], -1, -1), emb], dim=1)
        kpm = None
        if self.cfg.attention_mask and valid is not None:
            kpm = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], dim=1)
        for blk in self.blocks:
            x = blk(x, kpm)
        return x[:, 0], x[:, 1:]

    def forward(self, jets):
        return self.forward_embedded(self.token_embedding(jets), jets[..., 3] > 0.5)


def _glorot_(w: torch.Tensor, fan_in: int, fan_out: int) -> None:
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        w.uniform_(-limit, limit)


def keras_init(module: nn.Module) -> None:
    """Keras defaults: glorot_uniform kernels, zero biases. Keras'
    MultiHeadAttention uses EinsumDense kernels of shape (d, h, dk) for q/k/v
    (fan_in = h*d, fan_out = dk*d) and (h, dk, d) for the output projection
    (fan_in = dk*h, fan_out = d*h); plain Dense layers use (in, out)."""
    mha_linears = set()
    for m in module.modules():
        if isinstance(m, KerasMHA):
            mha_linears |= {id(m.q), id(m.k), id(m.v), id(m.o)}
            d = m.q.in_features
            for lin in (m.q, m.k, m.v):
                _glorot_(lin.weight, m.h * d, m.dk * d)
            _glorot_(m.o.weight, m.dk * m.h, d * m.h)
            for lin in (m.q, m.k, m.v, m.o):
                nn.init.zeros_(lin.bias)
    for m in module.modules():
        if isinstance(m, nn.Linear) and id(m) not in mha_linears:
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class ProjHead(nn.Module):
    def __init__(self, d_in: int, d_proj: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 8 * d_proj), nn.GELU(), nn.Linear(8 * d_proj, d_proj))

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


# ---------------------------- augmentation --------------------------------

def compact(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Move valid particles to the front, keeping their (pT-descending) order.
    The shared loader zeroes constituents outside the cone in place, which can
    leave holes; the official code assumes valid-first, zero-padded arrays."""
    order = torch.sort((~valid).to(torch.int8), dim=1, stable=True).indices
    return torch.gather(x, 1, order[..., None].expand(-1, -1, x.shape[-1]))


def prepare_jets(x: torch.Tensor, n_particles: int) -> torch.Tensor:
    """(B, N, 4) shared-dataset tensor -> leading ``n_particles`` (pT-sorted)."""
    x = compact(x.float(), x[..., 3] > 0.5)
    x = x[:, :n_particles]
    if x.shape[1] < n_particles:
        x = F.pad(x, (0, 0, 0, n_particles - x.shape[1]))
    return x


def augment(jets: torch.Tensor, split_mode: str = "official") -> torch.Tensor:
    """rotate -> smear -> split.

    ``split_mode="official"`` reproduces the released code exactly: its
    ``split_particles`` appends the daughters after the full 30-row array and
    then truncates to 30 rows, so daughters are always discarded and only the
    mother pT is scaled by a. ``"paper"`` keeps the daughters in the empty
    slots (pT conserving, as described in the paper)."""
    b, n, _ = jets.shape
    eta, phi, pt, valid = jets.unbind(-1)
    theta = (torch.rand(b, 1, device=jets.device) * 2 - 1) * math.pi
    c, s = torch.cos(theta), torch.sin(theta)
    eta, phi = c * eta - s * phi, s * eta + c * phi
    sigma = 3e-4 / pt.clamp_min(1e-6)
    eta = eta + torch.randn_like(eta) * sigma
    phi = phi + torch.randn_like(phi) * sigma
    phi = torch.where(phi > math.pi, phi - 2 * math.pi, torch.where(phi <= -math.pi, phi + 2 * math.pi, phi))
    v = valid > 0.5
    # Padded slots: the released code smears them too (pT = 0 is clipped to
    # 1e-6, so sigma = 300) and, without an attention mask, the network sees
    # these noisy zero-pT tokens during pre-training. "official" keeps that
    # behaviour; "paper" keeps padding exactly zero.
    if split_mode != "official":
        eta, phi = eta * v, phi * v
    jets = torch.stack([eta, phi, pt, valid], -1)
    # split_particles
    n_valid = v.sum(1)
    n_split = torch.minimum(n - n_valid, n_valid)
    scores = torch.rand(b, n, device=jets.device).masked_fill(~v, 2.0)
    order = scores.argsort(1)
    j = torch.arange(n, device=jets.device)[None]
    active = j < n_split[:, None]
    a = 0.3 + 0.4 * torch.rand(b, n, device=jets.device)
    src = torch.gather(jets, 1, order[..., None].expand(-1, -1, 4))
    out = jets.clone()
    mother_pt = torch.where(active, a * src[..., 2], src[..., 2])
    out.scatter_(1, order[..., None].expand(-1, -1, 4),
                 torch.stack([src[..., 0], src[..., 1], mother_pt, src[..., 3]], -1))
    if split_mode == "official":
        return out
    if split_mode != "paper":
        raise ValueError(f"Unknown split_mode {split_mode!r}.")
    dst = torch.where(active, n_valid[:, None] + j, order)
    daughter = torch.stack([src[..., 0], src[..., 1], (1 - a) * src[..., 2], torch.ones_like(a)], -1)
    cur = torch.gather(out, 1, dst[..., None].expand(-1, -1, 4))
    out.scatter_(1, dst[..., None].expand(-1, -1, 4), torch.where(active[..., None], daughter, cur))
    return out


def pt_ratio_masks(jets: torch.Tensor, p_mask: float, ratio_range: Tuple[float, float]) -> torch.Tensor:
    b, n, _ = jets.shape
    valid = jets[..., 3] > 0.5
    pt = jets[..., 2] * valid
    do = torch.rand(b, device=jets.device) < p_mask
    r = torch.where(do, ratio_range[0] + (ratio_range[1] - ratio_range[0]) * torch.rand(b, device=jets.device),
                    torch.zeros(b, device=jets.device))
    target = r * pt.sum(-1)
    keys = torch.rand(b, n, device=jets.device).masked_fill(~valid, 2.0)
    order = keys.argsort(-1)
    csum = torch.gather(pt, 1, order).cumsum(-1)
    hit = csum >= target[:, None]
    any_hit = hit.any(-1)
    k_first = hit.float().argmax(-1)
    n_valid = valid.sum(-1)
    k = torch.where(any_hit, k_first, n_valid - 1).clamp_min(0)
    curr = csum.gather(1, k[:, None]).squeeze(1)
    prev = torch.where(k > 0, csum.gather(1, (k - 1).clamp_min(0)[:, None]).squeeze(1), torch.zeros_like(curr))
    n_take = torch.where((curr - target).abs() <= (prev - target).abs(), k + 1, k)
    n_take = torch.minimum(n_take.clamp_min(1), n_valid - 1)
    n_take = torch.where(r > 0, n_take, torch.zeros_like(n_take))
    mask_sorted = torch.arange(n, device=jets.device)[None] < n_take[:, None]
    return torch.zeros_like(mask_sorted).scatter(1, order, mask_sorted)


# ------------------------------- loss --------------------------------------

def ce_teacher_student(t_logits, s_logits, temp_t, temp_s):
    p_t = F.softmax(t_logits.float() / temp_t, dim=-1).detach()
    return -(p_t * F.log_softmax(s_logits.float() / temp_s, dim=-1)).sum(-1).mean()


def jbot_loss(cls_s, cls_t, patch_s, patch_t, mask, center_cls, center_patch, temp_t, temp_s):
    loss_cls = ce_teacher_student(cls_t - center_cls, cls_s, temp_t, temp_s)
    if mask.any():
        loss_tok = ce_teacher_student((patch_t - center_patch)[mask], patch_s[mask], temp_t, temp_s)
    else:
        loss_tok = cls_s.new_zeros(())
    return loss_cls + loss_tok, loss_cls, loss_tok


def koleo_loss(cls, eps=1e-8):
    z = F.normalize(cls.float(), dim=-1)
    sim = z @ z.T
    sim = sim.masked_fill(torch.eye(len(z), dtype=torch.bool, device=z.device), -1e9)
    max_sim = sim.max(1).values.clamp(-1, 1)
    nn_dist = torch.sqrt((2 - 2 * max_sim).clamp_min(eps))
    return -torch.log(nn_dist + eps).mean()
