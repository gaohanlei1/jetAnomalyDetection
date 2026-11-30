"""Materialise jet images for the image baselines (train / val / test)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from benchmark import common as C
from models.jet_image_models import IMAGE_DATASET_FEATURES, gaussian_filter, jet_images


def images(segments, device, *, sigma=None, batch_size=2048, num_workers=4, keep_on_gpu=True):
    """Returns (images (N,1,40,40) float32, labels (N,))."""
    def fn(b):
        img = jet_images(b["x"], b["mask"])
        if sigma:
            img = gaussian_filter(img, sigma)
        return {"img": img}
    out = C.collect(C.make_loader(segments, IMAGE_DATASET_FEATURES, batch_size, shuffle=False,
                                  num_workers=num_workers), fn, device)
    x = torch.as_tensor(out["img"])
    if keep_on_gpu:
        x = x.to(device)
    return x, out["label"]


def image_stream(segments, device, batch_size: int, *, sigma=None, num_workers=4, seed=0):
    """Endless stream of training image batches (B, 1, 40, 40) built on the fly
    on ``device`` from a shuffled pass over ``segments`` (never materialises
    the whole 10M-jet pool). With ``steps x batch <= len(pool)`` every jet is
    used at most once."""
    loader = C.make_loader(segments, IMAGE_DATASET_FEATURES, batch_size, shuffle=True,
                           infinite=True, num_workers=num_workers, seed=seed, drop_last=True)
    for b in C.infinite_batches(loader):
        with torch.no_grad():
            img = jet_images(b["x"].to(device, non_blocking=True), b["mask"].to(device, non_blocking=True))
            if sigma:
                img = gaussian_filter(img, sigma)
        yield img


def take_cat(stream, k: int) -> torch.Tensor:
    """Concatenate the next ``k`` batches of a stream (larger effective batch)."""
    return torch.cat([next(stream) for _ in range(k)])


@torch.no_grad()
def stream_reduce(segments, device, fn, *, sigma=None, batch_size=4096, num_workers=4):
    """One deterministic pass; yields fn(image batch) for each batch (statistics)."""
    loader = C.make_loader(segments, IMAGE_DATASET_FEATURES, batch_size, shuffle=False,
                           num_workers=num_workers)
    for b in loader:
        img = jet_images(b["x"].to(device), b["mask"].to(device))
        if sigma:
            img = gaussian_filter(img, sigma)
        yield fn(img)


def minibatches(x: torch.Tensor, batch_size: int, shuffle: bool = True, drop_last: bool = False):
    idx = torch.randperm(len(x), device=x.device) if shuffle else torch.arange(len(x), device=x.device)
    stop = len(x) - (len(x) % batch_size if drop_last else 0)
    for i in range(0, stop, batch_size):
        yield x[idx[i:i + batch_size]]


def endless_minibatches(x: torch.Tensor, batch_size: int):
    """Infinite stream of shuffled minibatches (reshuffled at every pass)."""
    while True:
        yield from minibatches(x, batch_size, drop_last=len(x) >= batch_size)


def take(stream, n: int):
    for _ in range(n):
        yield next(stream)


@torch.no_grad()
def batched(fn, x: torch.Tensor, batch_size: int = 4096) -> np.ndarray:
    return torch.cat([fn(x[i:i + batch_size]).float() for i in range(0, len(x), batch_size)]).cpu().numpy()
