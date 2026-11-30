"""Official-ParT inputs, model factory and LR schedule for the benchmark.

Inputs follow ``data/JetClass/JetClass_full.yaml`` of
https://github.com/jet-universe/particle_transformer exactly:

    pf_features (17): part_pt_log (x-1.7)*0.7, part_e_log (x-2.0)*0.7,
        part_logptrel (x+4.7)*0.7, part_logerel (x+4.7)*0.7,
        part_deltaR (x-0.2)*4.0, part_charge, 5 x PID, tanh(d0val),
        clip(d0err, 0, 1), tanh(dzval), clip(dzerr, 0, 1), part_deta, part_dphi
        -- every standardised variable is clipped to [-5, 5] (weaver default).
    pf_vectors (4): px, py, pz, E
    pf_mask (1)

Padded slots repeat the jet's valid particles (weaver ``pad_mode: wrap``)
for features and vectors, the mask is zero-padded ("constant"), as in the
yaml. Like the yaml, the shared loader applies no Delta R particle selection
(its default ``dr_cut=False``, used by every benchmark method).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch

from models.part_official import ParticleTransformer

# Shared-dataset feature names needed to build the official inputs.
PART_DATASET_FEATURES = [
    "part_pt_log", "part_e_log", "part_logptrel", "part_logerel", "part_deltaR",
    "part_charge", "part_isChargedHadron", "part_isNeutralHadron", "part_isPhoton",
    "part_isElectron", "part_isMuon", "part_d0", "part_d0err", "part_dz", "part_dzerr",
    "part_deta", "part_dphi",
    "part_px", "part_py", "part_pz", "part_energy",
]
_STANDARDISE = {  # name: (subtract, multiply, clip_min, clip_max)
    "part_pt_log": (1.7, 0.7, -5.0, 5.0),
    "part_e_log": (2.0, 0.7, -5.0, 5.0),
    "part_logptrel": (-4.7, 0.7, -5.0, 5.0),
    "part_logerel": (-4.7, 0.7, -5.0, 5.0),
    "part_deltaR": (0.2, 4.0, -5.0, 5.0),
    "part_d0err": (0.0, 1.0, 0.0, 1.0),
    "part_dzerr": (0.0, 1.0, 0.0, 1.0),
}
NUM_PF_FEATURES = 17

# Official example_ParticleTransformer.py configuration.
OFFICIAL_PART_CONFIG = dict(
    pair_input_dim=4,
    use_pre_activation_pair=False,
    embed_dims=[128, 512, 128],
    pair_embed_dims=[64, 64, 64],
    num_heads=8,
    num_layers=8,
    num_cls_layers=2,
    block_params=None,
    cls_block_params={"dropout": 0, "attn_dropout": 0, "activation_dropout": 0},
    fc_params=[],
    activation="gelu",
    trim=True,
    for_inference=False,
    # Initialisation of the 2022 paper code (particle_transformer @34e2ee20ca /
    # weaver-core v0.4.17): PyTorch default init, nn.MultiheadAttention's
    # xavier in_proj with zero biases (``part2022_attention_init``), cls token
    # trunc_normal(0.02). weaver-core >= 0.5 defaults to moco init + fix_init.
    weight_init=None,
    fix_init=False,
)


def official_part_inputs(x: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(B, N, len(PART_DATASET_FEATURES)) -> features (B,17,N), vectors (B,4,N), mask (B,1,N).

    Valid particles are first moved to the front (stable, keeps the pT order):
    the shared loader zeroes out-of-cone constituents in place, while ParT's
    SequenceTrimmer requires all padding at the end."""
    order = torch.sort((~mask.bool()).to(torch.int8), dim=1, stable=True).indices
    x = torch.gather(x, 1, order[..., None].expand(-1, -1, x.shape[-1]))
    mask = torch.gather(mask, 1, order)
    # weaver pad_mode "wrap": slot j >= n takes particle j mod n (n = #valid)
    n = mask.sum(1, keepdim=True).long()
    j = torch.arange(x.shape[1], device=x.device)[None]
    src = torch.where(j < n, j, j % n.clamp_min(1))
    x = torch.gather(x, 1, src[..., None].expand(-1, -1, x.shape[-1]))
    cols = []
    for i, name in enumerate(PART_DATASET_FEATURES[:NUM_PF_FEATURES]):
        v = x[..., i]
        if name in _STANDARDISE:
            sub, mul, lo, hi = _STANDARDISE[name]
            v = ((v - sub) * mul).clamp(lo, hi)
        cols.append(v)
    m = mask.unsqueeze(1).to(x.dtype)
    has = (n > 0).to(x.dtype)[..., None]          # (B,1,1): empty jets stay all-zero
    feats = torch.stack(cols, dim=1) * has
    vecs = x[..., NUM_PF_FEATURES:NUM_PF_FEATURES + 4].transpose(1, 2) * has
    return feats, vecs, m


def part2022_attention_init(model: torch.nn.Module) -> None:
    """nn.MultiheadAttention._reset_parameters: xavier_uniform in_proj weight,
    zero in_proj / out_proj biases (out_proj weight keeps the Linear default)."""
    from models.part_official import Attention
    for m in model.modules():
        if isinstance(m, Attention):
            torch.nn.init.xavier_uniform_(m.in_proj.weight)
            if m.in_proj.bias is not None:
                torch.nn.init.zeros_(m.in_proj.bias)
            if m.out_proj.bias is not None:
                torch.nn.init.zeros_(m.out_proj.bias)


def build_official_part(num_classes: int | None) -> ParticleTransformer:
    model = ParticleTransformer(input_dim=NUM_PF_FEATURES, num_classes=num_classes,
                                **OFFICIAL_PART_CONFIG)
    part2022_attention_init(model)
    return model


def load_pretrained_jetclass_part(path: str, device: torch.device) -> ParticleTransformer:
    """Official 10-class JetClass ParT (trained on the full 100M training set)."""
    model = build_official_part(10)
    state = torch.load(path, map_location="cpu")
    state = {k.removeprefix("mod."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def part_forward(model: ParticleTransformer, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    feats, vecs, m = official_part_inputs(batch["x"], batch["mask"])
    return model(feats, v=vecs, mask=m)


def flat_decay_lambda(num_epochs: int):
    """weaver ``flat+decay``: constant LR, then the last 30% of epochs decay
    geometrically to 1% of the start LR (stepped once per epoch)."""
    num_decay = max(1, int(num_epochs * 0.3))
    first = num_epochs - num_decay
    gamma = 0.01 ** (1.0 / num_decay)
    return lambda epoch: gamma ** max(0, epoch - first + 1)
