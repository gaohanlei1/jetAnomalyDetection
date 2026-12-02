"""Jet-image baselines: CNN autoencoder, Normalized Autoencoder, Deep SVDD.

1) Convolutional autoencoder of M. Farina, Y. Nakai, D. Shih, "Searching for
   New Physics with Deep Autoencoders", PRD 101, 075021 (2020),
   arXiv:1808.08992, Appendix A.2 (Keras code reproduced layer by layer):
   Conv(128,3,relu)-MaxPool-Conv(128,3,relu)-MaxPool-Conv(128,3,relu)-
   Flatten-Dense(32,relu)-Dense(6) | Dense(32,relu)-Dense(12800,relu)-
   Reshape(10,10,128)-Conv(128,3,relu)-Up(2)-Conv(128,3,relu)-Up(2)-
   Conv(1,3)-softmax over the 1600 pixels. MSE loss, Adam (Keras defaults),
   batch 1024, early stopping (patience 3, min_delta 0). Score: MSE.

2) Normalized Autoencoder of B. M. Dillon, L. Favaro, T. Plehn, P. Sorrenson,
   M. Krämer, "A Normalized Autoencoder for LHC Triggers", SciPost Phys. Core
   6, 074 (2023), arXiv:2206.14225. Architecture, spectral norm and sampler
   follow https://github.com/heidelberg-hepml/normalized-autoencoders
   (models/modules.py ConvVAE / DeConvVAE, models/nae.py, models/sampling.py,
   configs/jet_nae/jet_test.yml): nh = 8, PReLU, z_dim 3 on the sphere,
   sigmoid output, on-manifold Langevin with the sampler of the released
   pretrained jet model (pretrained/gf1_convae_zdim3_*/jet_test.yml; z: 30
   steps, step 0.1, noise 5e-2, grad clip 1e-2, MH, spherical; decoded x
   clamped to x_bound [0, 1]; x: 30 steps, step 100, noise 1e-4 annealed as
   noise / (1 + step), grad clip 1e-2, MH, clamped to [0, 1]), replay buffer
   10k with ratio 0.95, gamma = 1 (squared negative energy), L2 weight 1e-8 on
   encoder and decoder, temperature 1. Energy = per-pixel MSE.

3) Deep SVDD of L. Ruff et al., ICML 2018,
   https://github.com/lukasruff/Deep-SVDD-PyTorch : the CIFAR-10 LeNet
   (conv 32/64/128 5x5, BN(eps 1e-4, affine=False), leaky ReLU, max-pool, no
   bias anywhere) with the autoencoder used for pre-training. For 40x40
   one-channel jet images the three pools give 5x5 maps, so the
   representation is 200 = 8 x 5 x 5 (the CIFAR net uses 128 = 8 x 4 x 4) and
   the decoder starts from an 8 x 5 x 5 map.

Jet images (shared by all three): 40 x 40 pixels of size
(Delta eta, Delta phi) = (0.029, 0.035) (NAE paper), constituent pT summed per
pixel, pre-processing "centre, rotate, flip, normalise": centre on the
pT-weighted centroid, rotate the principal axis to vertical, flip so that the
hardest quadrant is at the lower left, normalise the total intensity to 1.
The NAE additionally applies a Gaussian filter (sigma = 1 pixel, as in the
paper text; the released code applies a separable 2-D filter via two
gaussian_filter1d passes). Deviations: Farina et al. use 37 x 37 images
zero-padded to 40 x 40 (R = 1 jets); we reuse the NAE grid for R = 0.8. pT
outside the grid (mean 0.4% QCD / 0.7% top) is dropped and the image is
renormalised to the in-grid pT.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE_DATASET_FEATURES = ["part_ptrel", "part_deta", "part_dphi"]


# ------------------------------- images -----------------------------------

def jet_images(x: torch.Tensor, mask: torch.Tensor, npix: int = 40,
               pixel: Tuple[float, float] = (0.029, 0.035), preprocess: bool = True) -> torch.Tensor:
    """(B, N, 3) = (pT_rel, deta, dphi) -> (B, 1, npix, npix), sum = 1."""
    x = x.float()
    w = x[..., 0] * mask
    eta, phi = x[..., 1], x[..., 2]
    if preprocess:
        tot = w.sum(1, keepdim=True).clamp_min(1e-12)
        eta = eta - (w * eta).sum(1, keepdim=True) / tot
        phi = phi - (w * phi).sum(1, keepdim=True) / tot
        # principal axis of the pT-weighted inertia tensor -> vertical
        see = (w * eta * eta).sum(1)
        spp = (w * phi * phi).sum(1)
        sep = (w * eta * phi).sum(1)
        theta = 0.5 * torch.atan2(2 * sep, see - spp)        # major-axis angle wrt eta
        rot = (math.pi / 2 - theta)[:, None]
        c, s = torch.cos(rot), torch.sin(rot)
        eta, phi = c * eta - s * phi, s * eta + c * phi
        # flip so that the hardest quadrant is lower-left (eta < 0, phi < 0)
        fe = torch.where((w * (eta > 0)).sum(1) > (w * (eta < 0)).sum(1), -1.0, 1.0)[:, None]
        fp = torch.where((w * (phi > 0)).sum(1) > (w * (phi < 0)).sum(1), -1.0, 1.0)[:, None]
        eta, phi = eta * fe, phi * fp
    ie = torch.floor(eta / pixel[0] + npix / 2).long()
    ip = torch.floor(phi / pixel[1] + npix / 2).long()
    inside = (ie >= 0) & (ie < npix) & (ip >= 0) & (ip < npix) & mask
    flat = (ip.clamp(0, npix - 1) * npix + ie.clamp(0, npix - 1))
    img = torch.zeros(x.shape[0], npix * npix, device=x.device)
    img.scatter_add_(1, flat, w * inside)
    img = img / img.sum(1, keepdim=True).clamp_min(1e-12)
    # row = phi (vertical, "12 o'clock" = +phi), column = eta
    return img.view(-1, 1, npix, npix).flip(2)


def gaussian_filter(img: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """scipy.ndimage-style (mode='reflect', truncate=4) separable Gaussian."""
    radius = int(4.0 * sigma + 0.5)
    t = torch.arange(-radius, radius + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    img = F.pad(img, (radius, radius, 0, 0), mode="reflect")
    img = F.conv2d(img, k.view(1, 1, 1, -1))
    img = F.pad(img, (0, 0, radius, radius), mode="reflect")
    return F.conv2d(img, k.view(1, 1, -1, 1))


# --------------------------- Farina et al. CNN AE ---------------------------

class FarinaCNNAE(nn.Module):
    def __init__(self, latent: int = 6):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(1, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(12800, 32), nn.ReLU(), nn.Linear(32, latent))
        self.dec = nn.Sequential(
            nn.Linear(latent, 32), nn.ReLU(), nn.Linear(32, 12800), nn.ReLU(),
            nn.Unflatten(1, (128, 10, 10)),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 128, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(128, 1, 3, padding=1))
        self.apply(_keras_init)

    def forward(self, img):
        logits = self.dec(self.enc(img)).flatten(1)
        return F.softmax(logits.float(), dim=1).view_as(img)

    def score(self, img):
        return (self(img) - img.float()).pow(2).flatten(1).mean(1)


def _keras_init(m):
    """Keras defaults: glorot_uniform kernels, zero biases."""
    if isinstance(m, (nn.Conv2d, nn.Linear, nn.ConvTranspose2d)):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


# ------------------------- NAE (official modules) --------------------------

class _SpectralNorm:
    """models/spectral_norm.py of the official NAE repository (one power
    iteration per forward, unbounded)."""

    def __init__(self, name="weight"):
        self.name = name

    def compute_weight(self, module):
        dev = getattr(module, self.name + "_orig").device.type
        with torch.autocast(device_type=dev, enabled=False):
            return self._compute_weight(module)

    def _compute_weight(self, module):
        weight = getattr(module, self.name + "_orig").float()
        u = getattr(module, self.name + "_u")
        mat = weight.contiguous().view(weight.size(0), -1)
        with torch.no_grad():
            v = mat.t() @ u
            v = v / v.norm()
            u = mat @ v
            u = u / u.norm()
        sigma = u @ mat @ v
        return weight / sigma, u

    @staticmethod
    def apply(module, name="weight"):
        fn = _SpectralNorm(name)
        weight = getattr(module, name)
        del module._parameters[name]
        module.register_parameter(name + "_orig", weight)
        module.register_buffer(name, weight.data)
        module.register_buffer(name + "_u", weight.new_empty(weight.size(0)).normal_())
        module.register_forward_pre_hook(fn)
        return fn

    def __call__(self, module, inputs):
        w, u = self.compute_weight(module)
        setattr(module, self.name, w)
        setattr(module, self.name + "_u", u)


def spectral_norm(module, std=1.0):
    nn.init.normal_(module.weight, 0, std)
    if getattr(module, "bias", None) is not None:
        module.bias.data.zero_()
    _SpectralNorm.apply(module)
    return module


class NAEEncoder(nn.Module):
    """ConvVAE(nh=8, nh_bln=z, PReLU, out=linear, spectral_norm=True)."""

    def __init__(self, z_dim=3, nh=8, sn=True):
        super().__init__()
        sn_ = spectral_norm if sn else (lambda m: m)
        self.net = nn.Sequential(
            sn_(nn.Conv2d(1, nh, 3, 1, 1)), nn.PReLU(),
            sn_(nn.Conv2d(nh, nh, 3, 1, 1)), nn.PReLU(),
            nn.MaxPool2d(2, 2), nn.PReLU(),
            sn_(nn.Conv2d(nh, nh, 3, 1, 1)), nn.PReLU(),
            sn_(nn.Conv2d(nh, nh, 3, 1, 1)), nn.PReLU(),
            sn_(nn.Conv2d(nh, 1, 3, 1, 1)), nn.PReLU(),
            nn.Flatten(), sn_(nn.Linear(400, 100)), nn.PReLU(),
            sn_(nn.Linear(100, z_dim)))

    def forward(self, x):
        return self.net(x)


class NAEDecoder(nn.Module):
    """DeConvVAE(nh=8, nh_bln=z, PReLU, out=sigmoid, spectral_norm=True)."""

    def __init__(self, z_dim=3, nh=8, sn=True):
        super().__init__()
        sn_ = spectral_norm if sn else (lambda m: m)
        self.net = nn.Sequential(
            sn_(nn.Linear(z_dim, 100)), nn.PReLU(),
            sn_(nn.Linear(100, 400)), nn.PReLU(),
            nn.Unflatten(1, (1, 20, 20)),
            sn_(nn.ConvTranspose2d(1, nh, 3, 1, 1)), nn.PReLU(),
            sn_(nn.ConvTranspose2d(nh, nh, 3, 1, 1)), nn.PReLU(),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False), nn.PReLU(),
            sn_(nn.ConvTranspose2d(nh, nh, 3, 1, 1)), nn.PReLU(),
            sn_(nn.ConvTranspose2d(nh, 1, 3, 1, 1)), nn.Sigmoid())

    def forward(self, z):
        return self.net(z)


@dataclass
class NAEConfig:
    z_dim: int = 3
    z_step: int = 30
    z_stepsize: float = 0.1       # pretrained jet config (jet_test.yml in the repo root: 100)
    z_noise_std: float = 0.05     # (repo-root config: 0.01)
    z_clip_grad: float = 0.01
    x_step: int = 30
    x_stepsize: float = 100.0     # (repo-root config: 50)
    x_noise_std: float = 1e-4
    x_noise_anneal: bool = True   # noise / (1 + step)
    x_bound: tuple = (0.0, 1.0)
    x_clip_grad: float = 0.01
    mh: bool = True
    mh_z: bool = True
    buffer_size: int = 10000
    replay_ratio: float = 0.95
    gamma: float = 1.0
    l2_norm_reg: float = 1e-8
    l2_norm_reg_en: float = 1e-8
    temperature: float = 1.0
    # Paper Table 1
    ae_lr: float = 1e-3
    ae_iterations: int = 15_000
    ae_batch_size: int = 2048
    ae_clip_grad: float = 0.1
    nae_lr: float = 1e-5
    nae_iterations: int = 40_000
    nae_batch_size: int = 128
    paper_train_size: int = 100_000


def _clip_vector_norm(x, max_norm):
    """sampling.py::clip_vector_norm (norm over the LAST dim, as released)."""
    norm = x.norm(dim=-1, keepdim=True)
    return x * ((norm < max_norm).float() + (norm > max_norm).float() * max_norm / norm + 1e-6)


def sample_langevin(x, energy, stepsize, n_steps, noise_scale, clip_grad, spherical, mh, temperature=1.0,
                    clip_x=None, noise_anneal=False):
    """sampling.py::sample_langevin_v2 (clip_x clamps, reject_boundary=False;
    noise_anneal: noise / (1 + step))."""
    x = x.detach().requires_grad_(True)
    e_x = energy(x)
    g_x = torch.autograd.grad(e_x.sum(), x)[0]
    if clip_grad is not None:
        g_x = _clip_vector_norm(g_x, clip_grad)
    noise_scale_ = noise_scale
    for i_step in range(n_steps):
        noise = torch.randn_like(x) * noise_scale_
        y = (x - stepsize * g_x / temperature + noise).detach()
        if clip_x is not None:
            y = y.clamp(clip_x[0], clip_x[1])
        if spherical:
            y = y / y.norm(dim=1, p=2, keepdim=True).clamp_min(1e-12)
        y.requires_grad_(True)
        e_y = energy(y)
        g_y = torch.autograd.grad(e_y.sum(), y)[0]
        if clip_grad is not None:
            g_y = _clip_vector_norm(g_y, clip_grad)
        if mh:
            y_to_x = ((g_x + g_y) * stepsize - noise).view(len(x), -1).norm(dim=1, keepdim=True) ** 2
            x_to_y = noise.view(len(x), -1).norm(dim=1, keepdim=True) ** 2
            transition = -(y_to_x - x_to_y) / 4 / stepsize
            prob = -e_y + e_x
            accept = torch.exp((transition[:, 0] + prob) / temperature)
            reject = torch.rand_like(accept) > accept
            with torch.no_grad():
                y = y.detach().clone()
                y[reject] = x[reject].detach()
            e_y = torch.where(reject, e_x, e_y)
            g_y = torch.where(reject.view(-1, *[1] * (g_y.ndim - 1)), g_x, g_y)
            y.requires_grad_(True)
        x, e_x, g_x = y, e_y.detach(), g_y.detach()
        if noise_anneal:
            noise_scale_ = noise_scale / (1 + i_step)
    return x.detach()


class NAE(nn.Module):
    def __init__(self, cfg: NAEConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = NAEEncoder(cfg.z_dim)
        self.decoder = NAEDecoder(cfg.z_dim)
        self.buffer: deque = deque(maxlen=cfg.buffer_size)

    def encode(self, x):
        z = self.encoder(x)
        # eps: without it a latent at the origin gives 0/0 = NaN (or an infinite
        # gradient), which one batch spreads to every weight -- the likely cause of
        # the sudden NaN in 6 of 10 LOCO AE pre-trainings (2026-11-30 runs)
        return z / z.norm(dim=1, keepdim=True).clamp_min(1e-12)

    def energy(self, x):
        """Per-pixel MSE (models/nae.py::forward)."""
        recon = self.decoder(self.encode(x))
        return (x.float() - recon.float()).pow(2).flatten(1).mean(1)

    def _weight_norm(self, net):
        return sum((p.float() ** 2).sum() for p in net.parameters())

    def regulariser(self):
        return (self.cfg.l2_norm_reg * self._weight_norm(self.decoder)
                + self.cfg.l2_norm_reg_en * self._weight_norm(self.encoder))

    def _initial_z(self, n, device):
        n_replay = int((torch.rand(n) < self.cfg.replay_ratio).sum()) if self.buffer else 0
        parts = []
        if n_replay:
            idx = torch.randint(len(self.buffer), (n_replay,))
            parts.append(torch.stack([self.buffer[i] for i in idx.tolist()]).to(device))
        parts.append(torch.randn(n - n_replay, self.cfg.z_dim, device=device))
        z0 = torch.cat(parts)
        return z0 / z0.norm(dim=1, keepdim=True)

    def sample(self, n, device):
        """On-manifold initialisation: latent chain, decode, visible chain."""
        c = self.cfg
        z0 = self._initial_z(n, device)
        z = sample_langevin(z0, lambda z: self.energy(self.decoder(z)), c.z_stepsize, c.z_step,
                            c.z_noise_std, c.z_clip_grad, True, c.mh_z, c.temperature)
        for row in z.detach().cpu():
            self.buffer.append(row)
        x0 = self.decoder(z).detach()
        if c.x_bound is not None:
            x0 = x0.clamp(c.x_bound[0], c.x_bound[1])
        return sample_langevin(x0, self.energy, c.x_stepsize, c.x_step, c.x_noise_std,
                               c.x_clip_grad, False, c.mh, c.temperature,
                               clip_x=c.x_bound, noise_anneal=c.x_noise_anneal)

    def nae_loss(self, x):
        x_neg = self.sample(len(x), x.device)
        neg_e = self.energy(x_neg)
        pos_e = self.energy(x)
        loss = pos_e.mean() - neg_e.mean() + self.cfg.gamma * (neg_e ** 2).mean() + self.regulariser()
        return loss, pos_e.detach(), neg_e.detach()


# -------------------------------- Deep SVDD --------------------------------

class DeepSVDDLeNet(nn.Module):
    """CIFAR10_LeNet adapted to 1 x 40 x 40 (rep_dim = 8 * 5 * 5)."""

    rep_dim = 200

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv1 = nn.Conv2d(1, 32, 5, bias=False, padding=2)
        self.bn2d1 = nn.BatchNorm2d(32, eps=1e-04, affine=False)
        self.conv2 = nn.Conv2d(32, 64, 5, bias=False, padding=2)
        self.bn2d2 = nn.BatchNorm2d(64, eps=1e-04, affine=False)
        self.conv3 = nn.Conv2d(64, 128, 5, bias=False, padding=2)
        self.bn2d3 = nn.BatchNorm2d(128, eps=1e-04, affine=False)
        self.fc1 = nn.Linear(128 * 5 * 5, self.rep_dim, bias=False)

    def forward(self, x):
        x = self.pool(F.leaky_relu(self.bn2d1(self.conv1(x))))
        x = self.pool(F.leaky_relu(self.bn2d2(self.conv2(x))))
        x = self.pool(F.leaky_relu(self.bn2d3(self.conv3(x))))
        return self.fc1(x.flatten(1))


class DeepSVDDLeNetAE(nn.Module):
    rep_dim = 200

    def __init__(self):
        super().__init__()
        g = nn.init.calculate_gain("leaky_relu")
        self.encoder = DeepSVDDLeNet()
        for m in (self.encoder.conv1, self.encoder.conv2, self.encoder.conv3):
            nn.init.xavier_uniform_(m.weight, gain=g)
        self.bn1d = nn.BatchNorm1d(self.rep_dim, eps=1e-04, affine=False)
        self.deconv1 = nn.ConvTranspose2d(8, 128, 5, bias=False, padding=2)
        self.bn2d4 = nn.BatchNorm2d(128, eps=1e-04, affine=False)
        self.deconv2 = nn.ConvTranspose2d(128, 64, 5, bias=False, padding=2)
        self.bn2d5 = nn.BatchNorm2d(64, eps=1e-04, affine=False)
        self.deconv3 = nn.ConvTranspose2d(64, 32, 5, bias=False, padding=2)
        self.bn2d6 = nn.BatchNorm2d(32, eps=1e-04, affine=False)
        self.deconv4 = nn.ConvTranspose2d(32, 1, 5, bias=False, padding=2)
        for m in (self.deconv1, self.deconv2, self.deconv3, self.deconv4):
            nn.init.xavier_uniform_(m.weight, gain=g)

    def forward(self, x):
        e = self.encoder
        x = e.pool(F.leaky_relu(e.bn2d1(e.conv1(x))))
        x = e.pool(F.leaky_relu(e.bn2d2(e.conv2(x))))
        x = e.pool(F.leaky_relu(e.bn2d3(e.conv3(x))))
        x = self.bn1d(e.fc1(x.flatten(1)))
        x = F.leaky_relu(x.view(-1, 8, 5, 5))
        x = F.interpolate(F.leaky_relu(self.bn2d4(self.deconv1(x))), scale_factor=2)
        x = F.interpolate(F.leaky_relu(self.bn2d5(self.deconv2(x))), scale_factor=2)
        x = F.interpolate(F.leaky_relu(self.bn2d6(self.deconv3(x))), scale_factor=2)
        return torch.sigmoid(self.deconv4(x))


def global_contrast_normalization_l1(img: torch.Tensor) -> torch.Tensor:
    x = img.flatten(1)
    x = x - x.mean(1, keepdim=True)
    x = x / x.abs().mean(1, keepdim=True).clamp_min(1e-12)
    return x.view_as(img)
