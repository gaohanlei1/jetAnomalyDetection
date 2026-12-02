"""Shared infrastructure for the JetClass anomaly-detection benchmark.

Everything that must be IDENTICAL across methods lives here:

* task definitions (which JetClass classes are background / signal),
* the event manifests (train / reference / injection / validation / test),
  built from disjoint shard slices with fixed seeds,
* exact signal injection (contamination) counts,
* the frozen-representation scores (kNN, Mahalanobis) and the linear CWoLa
  probe used for every representation-learning method,
* the metrics and the on-disk result format.

Method-specific code (models, augmentations, losses, training loops) lives
in ``models/`` and in ``benchmark/train_<method>.py``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets.jetclass_streaming import (  # noqa: E402
    JETCLASS_ROOT_LABELS,
    JetClassSegment,
    JetClassSegmentDataset,
    collate_benchmark,
    make_label_segments,
)

DEFAULT_DATA_ROOT = os.environ.get(
    "JETCLASS_ROOT", "/HEP/export/home/lwang223/JetClass/JetClass/Pythia"
)
CLASSES = list(JETCLASS_ROOT_LABELS)
SHORT = {label: label.removeprefix("label_") for label in CLASSES}
FROM_SHORT = {v: k for k, v in SHORT.items()}

# ----------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------

SM4_BACKGROUNDS = ["label_QCD", "label_Wqq", "label_Zqq", "label_Tbqq"]


@dataclass(frozen=True)
class Task:
    name: str
    backgrounds: Tuple[str, ...]
    signals: Tuple[str, ...]

    def to_dict(self):
        return {"name": self.name, "backgrounds": list(self.backgrounds),
                "signals": list(self.signals)}


def get_task(name: str) -> Task:
    """``qcd`` | ``sm4`` | ``loco_<Class>`` (e.g. ``loco_Hbb``)."""
    if name == "qcd":
        bkg = ["label_QCD"]
    elif name == "sm4":
        bkg = list(SM4_BACKGROUNDS)
    elif name.startswith("loco_"):
        held = FROM_SHORT.get(name.removeprefix("loco_"))
        if held is None:
            raise ValueError(f"Unknown held-out class in {name!r}.")
        bkg = [c for c in CLASSES if c != held]
    else:
        raise ValueError(f"Unknown task {name!r}.")
    sig = [c for c in CLASSES if c not in bkg]
    return Task(name, tuple(bkg), tuple(sig))


def all_task_names() -> List[str]:
    return ["qcd", "sm4"] + [f"loco_{SHORT[c]}" for c in CLASSES]


# ----------------------------------------------------------------------
# Manifests
# ----------------------------------------------------------------------
# Disjoint shard roles (fractions of the sorted per-class shard list).
# train_100M has 100 shards x 100k events per class, val_5M 5 x 100k,
# test_20M 20 x 100k.
ROLE_SLICES = {
    # Training pool: N_TRAIN events of the task's background classes drawn from
    # the WHOLE train split (QCD task = all 10M QCD train events). Weak
    # supervision splits this same pool into two halves (mixture / reference).
    "train": ("train_100M", (0.0, 1.0)),
    # Injected signal: a signal class is never a background of its task, so
    # its train shards are otherwise unused.
    "inject": ("train_100M", (0.8, 1.0)),
    "val": ("val_5M", (0.0, 0.6)),             # background validation
    "val_inject": ("val_5M", (0.6, 1.0)),      # signal injected into validation
    "test": ("test_20M", (0.0, 1.0)),          # fixed test set, all classes
}


# Data protocol: every method trains on the same N_TRAIN = 10M unique jets of
# the task's background classes (78,125 steps x 128), split evenly over the
# classes (QCD: all 10M QCD train jets; sm4: 2.5M per class; LOCO: 10M/9 per
# class), in ONE pass -- no training jet is used twice. Each method keeps its
# paper batch size (steps = N / batch, rounded down) and its LR schedule shape,
# rescaled to the same FRACTION of training. Multi-phase methods consume
# disjoint consecutive parts of the single pass.
N_TRAIN = 78_125 * 128
TRAIN_JETS = N_TRAIN


def paper_epoch_steps(paper_train_size: int, batch_size: int) -> int:
    return math.ceil(paper_train_size / batch_size)


def budget_steps(args, batch_size: int, share: float = 1.0) -> int:
    """Optimiser steps for ``share`` of the common jet budget at ``batch_size``."""
    if getattr(args, "max_steps", None):
        return int(args.max_steps)
    return max(1, int(args.train_jets * share) // batch_size)


@dataclass
class DataConfig:
    data_root: str = DEFAULT_DATA_ROOT
    n_train: int = 1_000_000          # background events of the training pool
    n_val: int = 100_000              # background events for validation
    n_test_per_class: int = 100_000   # test events per JetClass class
    seed: int = 0                     # manifest seed (fixed across methods!)
    max_num_particles: int = 128

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        g = parser.add_argument_group("benchmark data")
        g.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
        g.add_argument("--task", required=True, help="qcd | sm4 | loco_<Class>")
        g.add_argument("--n-train", type=int, default=N_TRAIN,
                       help="Unique background training events, IDENTICAL for every method "
                            "(same manifest). Default: 10M.")
        g.add_argument("--n-val", type=int, default=100_000)
        g.add_argument("--n-test-per-class", type=int, default=100_000)
        g.add_argument("--manifest-seed", type=int, default=0,
                       help="Seed of the event manifests. Keep fixed across methods.")
        g.add_argument("--contamination-label", default=None,
                       help="Signal class injected into the (unsupervised) training set.")
        g.add_argument("--contamination-fraction", type=float, default=0.0,
                       help="Signal fraction eps = S / (S + B) injected into training.")
        g.add_argument("--injection-seed", type=int, default=0,
                       help="Seed for WHICH signal events are injected.")
        g.add_argument("--num-workers", type=int, default=4)

    @staticmethod
    def from_args(args) -> "DataConfig":
        return DataConfig(
            data_root=args.data_root,
            n_train=int(args.n_train),
            n_val=int(args.n_val),
            n_test_per_class=int(args.n_test_per_class),
            seed=int(args.manifest_seed),
        )


def _split_evenly(total: int, labels: Sequence[str]) -> Dict[str, int]:
    base, rem = divmod(int(total), len(labels))
    return {label: base + int(i < rem) for i, label in enumerate(labels)}


def num_injected(n_background: int, fraction: float) -> int:
    """Signal count so that S / (S + B) = fraction (rounded to nearest)."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError("signal fraction must be in [0, 1).")
    return int(round(fraction * n_background / (1.0 - fraction)))


def background_segments(cfg: DataConfig, task: Task, role: str, n_events: int,
                        weak: int = -1) -> List[JetClassSegment]:
    split, frac = ROLE_SLICES[role]
    split_dir = os.path.join(cfg.data_root, split)
    segs: List[JetClassSegment] = []
    for label, n in _split_evenly(n_events, task.backgrounds).items():
        segs += make_label_segments(split_dir, label, n, file_fraction=frac,
                                    seed=cfg.seed, weak=weak, source="background")
    return segs


def injected_segments(cfg: DataConfig, label: str, count: int, role: str = "inject",
                      seed: int = 0, weak: int = -1) -> List[JetClassSegment]:
    if count <= 0:
        return []
    split, frac = ROLE_SLICES[role]
    return make_label_segments(os.path.join(cfg.data_root, split), label, count,
                               file_fraction=frac, seed=1000 + seed, random_offset=True,
                               weak=weak, source="injected")


def training_segments(cfg: DataConfig, task: Task, contamination_label: Optional[str] = None,
                      contamination_fraction: float = 0.0, injection_seed: int = 0,
                      weak: int = 1) -> List[JetClassSegment]:
    """Background training pool (+ optional injected signal = CWoLa mixture)."""
    segs = background_segments(cfg, task, "train", cfg.n_train, weak=weak)
    if contamination_fraction > 0:
        if contamination_label is None:
            raise ValueError("contamination_fraction > 0 needs a contamination label.")
        if contamination_label in task.backgrounds:
            raise ValueError("The injected class must not be a background of the task.")
        k = num_injected(cfg.n_train, contamination_fraction)
        segs += injected_segments(cfg, contamination_label, k, "inject", injection_seed, weak)
    return segs


def contaminated_pool(cfg: DataConfig, task: Task, args, n_background: int,
                      weak: int = -1) -> List[JetClassSegment]:
    """First ``n_background`` events of the training pool + injected signal at
    the run's contamination fraction (same events as in training)."""
    sub = DataConfig(**{**asdict(cfg), "n_train": int(n_background)})
    return training_segments(sub, task, args.contamination_label, args.contamination_fraction,
                             args.injection_seed, weak=weak)


def first_events(segments: Sequence[JetClassSegment], n_events: int) -> List[JetClassSegment]:
    """First ``n_events`` events, split evenly over the labels present (keeps
    each label's segment order)."""
    from collections import defaultdict
    by_label: Dict[str, List[JetClassSegment]] = defaultdict(list)
    for seg in segments:
        by_label[seg.label].append(seg)
    out: List[JetClassSegment] = []
    for label, n in _split_evenly(n_events, sorted(by_label)).items():
        for seg in by_label[label]:
            if n <= 0:
                break
            take = min(seg.num_events, n)
            out.append(JetClassSegment(seg.filepath, seg.label, seg.entry_start,
                                       seg.entry_start + take, seg.weak, seg.source))
            n -= take
        if n > 0:
            raise ValueError(f"Not enough {label} events for first_events.")
    return out


def weak_halves(cfg: DataConfig, task: Task, n_each: Optional[int] = None
                ) -> Tuple[List[JetClassSegment], List[JetClassSegment]]:
    """Weak supervision on the SAME 10M training pool: the first half of every
    class -> mixture background (weak label 1), the second half -> reference
    (weak label 0). ``n_each`` caps each side (default: the full halves)."""
    pool = background_segments(cfg, task, "train", cfg.n_train)
    a, b = halve_by_label(pool)
    if n_each is not None:
        a, b = first_events(a, n_each), first_events(b, n_each)
    return relabel(a, 1), relabel(b, 0)


def reference_segments(cfg: DataConfig, task: Task, n_events: Optional[int] = None):
    return weak_halves(cfg, task, n_events)[1]


def validation_segments(cfg: DataConfig, task: Task, contamination_label: Optional[str] = None,
                        contamination_fraction: float = 0.0, injection_seed: int = 0,
                        weak: int = 1, n_events: Optional[int] = None):
    n = n_events or cfg.n_val
    segs = background_segments(cfg, task, "val", n, weak=weak)
    if contamination_fraction > 0 and contamination_label is not None:
        k = num_injected(n, contamination_fraction)
        segs += injected_segments(cfg, contamination_label, k, "val_inject", injection_seed, weak)
    return segs


def halve_by_label(segments: Sequence[JetClassSegment]) -> Tuple[List[JetClassSegment], List[JetClassSegment]]:
    """Split every label's events into two equal halves (keeps composition)."""
    from collections import defaultdict
    by_label: Dict[str, List[JetClassSegment]] = defaultdict(list)
    for seg in segments:
        by_label[seg.label].append(seg)
    first: List[JetClassSegment] = []
    second: List[JetClassSegment] = []
    for label, segs in by_label.items():
        half = sum(s.num_events for s in segs) // 2
        for seg in segs:
            take = min(seg.num_events, max(0, half))
            if take > 0:
                first.append(JetClassSegment(seg.filepath, seg.label, seg.entry_start,
                                             seg.entry_start + take, seg.weak, seg.source))
            if take < seg.num_events:
                second.append(JetClassSegment(seg.filepath, seg.label, seg.entry_start + take,
                                              seg.entry_stop, seg.weak, seg.source))
            half -= take
    return first, second


def relabel(segments: Sequence[JetClassSegment], weak: int) -> List[JetClassSegment]:
    return [JetClassSegment(s.filepath, s.label, s.entry_start, s.entry_stop, weak, s.source)
            for s in segments]


def test_segments(cfg: DataConfig, labels: Sequence[str] = CLASSES) -> List[JetClassSegment]:
    """Fixed test set shared by ALL tasks and methods (independent of task)."""
    split_dir = os.path.join(cfg.data_root, ROLE_SLICES["test"][0])
    segs: List[JetClassSegment] = []
    for label in labels:
        segs += make_label_segments(split_dir, label, cfg.n_test_per_class,
                                    file_fraction=ROLE_SLICES["test"][1], seed=cfg.seed,
                                    source="test")
    return segs


def make_loader(segments: Sequence[JetClassSegment], particle_features: Sequence[str],
                batch_size: int, *, shuffle: bool, infinite: bool = False,
                jet_features: Sequence[str] = (), num_workers: int = 4, seed: int = 0,
                drop_last: bool = False, max_num_particles: int = 128,
                prefetch_factor: int = 4, dr_cut: bool = False) -> DataLoader:
    ds = JetClassSegmentDataset(segments, particle_features, max_num_particles,
                                jet_features=jet_features, shuffle=shuffle,
                                infinite=infinite, seed=seed, dr_cut=dr_cut)
    kwargs = dict(batch_size=batch_size, collate_fn=collate_benchmark,
                  num_workers=num_workers, drop_last=drop_last,
                  pin_memory=torch.cuda.is_available())
    if num_workers > 0:
        kwargs.update(persistent_workers=infinite, prefetch_factor=prefetch_factor,
                      multiprocessing_context="spawn")
    return DataLoader(ds, **kwargs)


def save_manifest(path: Path, **named_segments: Sequence[JetClassSegment]) -> None:
    payload = {k: [s.to_dict() for s in v] for k, v in named_segments.items()}
    path.write_text(json.dumps(payload, indent=1))


# ----------------------------------------------------------------------
# Runtime helpers
# ----------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool = True):
    """bf16 autocast used by every benchmark model forward pass."""
    if not enabled or device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def infinite_batches(loader: DataLoader) -> Iterable[Dict[str, torch.Tensor]]:
    while True:
        yielded = False
        for batch in loader:
            yielded = True
            yield batch
        if not yielded:
            raise RuntimeError("Training loader yielded no batch.")


def cached_batches(loader: DataLoader, max_batches: Optional[int] = None) -> List[Dict[str, torch.Tensor]]:
    """Materialise a (small) finite loader once, e.g. a validation set."""
    out = []
    for i, b in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        out.append(b)
    return out


class History:
    """Loss bookkeeping and the training-curve plot of the benchmark scripts.

    Every ``log_train`` call is one optimizer step on ``batch_size`` jets, so
    the plot's x-axis is the true optimizer step and its top axis the number
    of training jets seen (which is what the equal-data protocol fixes).
    Multi-phase methods call ``set_stage`` when the phase (and possibly the
    batch size) changes; phase boundaries are drawn as vertical lines.
    """

    def __init__(self, keys: Sequence[str], output_dir: Path, title: str,
                 batch_size: Optional[int] = None, stage: Optional[str] = None):
        self.keys = list(keys)
        self.train = {k: [] for k in self.keys}
        self.val = {k: [] for k in self.keys}
        self.epoch_end_steps: List[int] = []   # legacy: index into the train points
        self.best_val = float("inf")
        self.output_dir = Path(output_dir)
        self.title = title
        self._running = {k: [] for k in self.keys}
        self.batch_size = batch_size
        self.step = 0
        self.jets = 0
        self.train_steps: List[int] = []
        self.train_jets: List[int] = []
        self.val_steps: List[int] = []
        self.val_jets: List[int] = []
        self.stages: List[dict] = []
        if stage is not None:
            self.set_stage(stage, batch_size)

    def set_stage(self, name: str, batch_size: Optional[int] = None) -> None:
        if batch_size is not None:
            self.batch_size = batch_size
        self.stages.append({"name": name, "step": self.step, "jets": self.jets,
                            "batch_size": self.batch_size})

    def log_train(self, values: Dict[str, float]) -> None:
        self.step += 1
        self.jets += int(self.batch_size or 0)
        for k in self.keys:
            if k in values:
                self._running[k].append(float(values[k]))

    def flush_train(self) -> None:
        """Average the running window into one plotted train point."""
        for k in self.keys:
            vals = self._running[k]
            self.train[k].append(float(np.mean(vals)) if vals else float("nan"))
            self._running[k] = []
        self.train_steps.append(self.step)
        self.train_jets.append(self.jets)

    def log_val(self, values: Dict[str, float], step: int) -> bool:
        for k in self.keys:
            self.val[k].append(float(values.get(k, float("nan"))))
        self.epoch_end_steps.append(len(self.train[self.keys[0]]))
        self.val_steps.append(self.step)
        self.val_jets.append(self.jets)
        total = float(values.get(self.keys[0], float("inf")))
        improved = total < self.best_val
        if improved:
            self.best_val = total
        return improved

    def plot(self) -> None:
        if not self.train[self.keys[0]]:
            return
        try:
            plot_history(self.to_dict(), self.output_dir / "loss.png", self.title, self.keys)
        except Exception as exc:  # plotting must never kill a training run
            print(f"[warn] progress plot failed: {exc}")

    def to_dict(self):
        return {"train": self.train, "val": self.val, "epoch_end_steps": self.epoch_end_steps,
                "best_val": self.best_val, "train_steps": self.train_steps,
                "train_jets": self.train_jets, "val_steps": self.val_steps,
                "val_jets": self.val_jets, "stages": self.stages}


def plot_history(h: dict, path: Path, title: str, keys: Optional[Sequence[str]] = None) -> None:
    """Loss curves vs optimizer step (bottom axis) and training jets seen (top)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = [k for k in (keys or h["train"].keys()) if h["train"].get(k)]
    ts, tj = np.asarray(h["train_steps"], float), np.asarray(h["train_jets"], float)
    vs = np.asarray(h["val_steps"], float)
    fig, axes = plt.subplots(len(keys), 1, figsize=(10, 3.4 * len(keys) + 0.6), sharex=True,
                             layout="constrained", squeeze=False)
    for ax, k in zip(axes[:, 0], keys):
        tr = np.asarray(h["train"][k], float)
        ax.plot(ts[:len(tr)], tr, label="Train", alpha=0.8)
        va = np.asarray(h["val"].get(k, []), float)
        if len(va) and np.isfinite(va).any() and not np.allclose(va, tr[:len(va)], equal_nan=True):
            ax.plot(vs[:len(va)], va, label="Validation", alpha=0.8)
        for st in h.get("stages", [])[1:]:
            ax.axvline(st["step"], color="gray", ls="--", lw=0.8)
        ax.set_ylabel(k.replace("_", " "))
        fin = tr[np.isfinite(tr)]
        if len(fin) and fin.min() > 0 and fin.max() / fin.min() > 100:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8)
    if h.get("stages"):
        top = axes[0, 0]
        for st in h["stages"]:
            top.text(st["step"], 1.0, f" {st['name']} (batch {st['batch_size']})",
                     transform=top.get_xaxis_transform(), va="top", fontsize=8, color="gray")
    axes[-1, 0].set_xlabel("optimizer step")
    if len(ts) and tj[-1] > 0:
        xs, js = np.concatenate([[0.0], ts]), np.concatenate([[0.0], tj]) / 1e6
        # extend linearly past both ends so the axis margins keep the right scale
        b0 = js[1] / max(xs[1], 1.0)
        b1 = (js[-1] - js[-2]) / max(xs[-1] - xs[-2], 1.0) if len(xs) > 2 else b0
        big = 10 * xs[-1]
        xs = np.concatenate([[-big], xs, [xs[-1] + big]])
        js = np.concatenate([[-big * b0], js, [js[-1] + big * b1]])
        sec = axes[0, 0].secondary_xaxis(
            "top", functions=(lambda x: np.interp(x, xs, js), lambda m: np.interp(m, js, xs)))
        sec.set_xlabel("training jets seen [M]")
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_json(path: Path, payload) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default))
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "to_dict"):
        return o.to_dict()
    raise TypeError(type(o))


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    DataConfig.add_arguments(p)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=0, help="Training seed.")
    p.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast.")
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--train-jets", type=int, default=TRAIN_JETS,
                   help="Training jets processed by every method (steps x batch), single "
                        "pass over the pool. Default: 78,125 x 128 = 10M.")
    p.add_argument("--max-steps", type=int, default=None,
                   help="Override the paper-derived number of optimizer steps (smoke tests).")
    p.add_argument("--knn-ks", type=str, default="1,5,10,30,100")
    p.add_argument("--bank-size", type=int, default=1_000_000,
                   help="kNN / Mahalanobis bank: the first N events of the training pool "
                        "(subset of the jets the method trained on). Default 1M.")
    p.add_argument("--cwola-fractions", type=str, default="",
                   help="Comma list of signal fractions for the frozen-representation "
                        "linear CWoLa probe (empty = skip).")
    p.add_argument("--cwola-seeds", type=str, default="0")
    p.add_argument("--probe-n-mixture", type=int, default=None,
                   help="Mixture (and reference) size of the linear CWoLa probe on frozen "
                        "representations, taken from the two halves of the training pool. "
                        "Default: the full halves (5M + 5M, the same pool as IAD).")
    p.add_argument("--eval-only", action="store_true",
                   help="Skip training: load the saved final model from --output-dir and re-run "
                        "the (fp32) evaluation, overwriting the result files in place.")
    p.add_argument("--cwola-n-mixture", type=int, default=None,
                   help="Background events in the CWoLa mixture (and reference).")
    return p


def post_training_eval(encode, particle_features, cfg: "DataConfig", task: "Task", out: Path,
                       device: torch.device, args, extra_scores=None, jet_features=()) -> None:
    """Common evaluation for every representation method.

    The kNN / Mahalanobis bank is drawn from the method's own (possibly
    contaminated) training pool, with the same signal fraction."""
    evaluate_frozen_encoder(encode, particle_features, cfg, task, out, device,
                            ks=parse_ints(args.knn_ks), bank_size=bank_events(args, cfg),
                            batch_size=args.eval_batch_size, num_workers=args.num_workers,
                            extra_scores=extra_scores, jet_features=jet_features,
                            bank_segments=contaminated_pool(cfg, task, args, bank_events(args, cfg)))
    if args.cwola_fractions:
        linear_cwola_probe(encode, particle_features, cfg, task, out, device,
                           fractions=parse_floats(args.cwola_fractions),
                           seeds=parse_ints(args.cwola_seeds), batch_size=args.eval_batch_size,
                           num_workers=args.num_workers, n_mixture=args.probe_n_mixture)


def bank_events(args, cfg: "DataConfig") -> int:
    """kNN / Mahalanobis bank size (a prefix subset of the training pool)."""
    return cfg.n_train if args.bank_size is None else min(args.bank_size, cfg.n_train)


def prepare_run(args, method: str) -> Tuple[DataConfig, Task, Path]:
    cfg = DataConfig.from_args(args)
    task = get_task(args.task)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    meta = {"method": method, "task": task.to_dict(), "data": asdict(cfg),
            "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "contamination": {"label": args.contamination_label,
                              "fraction": args.contamination_fraction,
                              "num_injected": num_injected(cfg.n_train, args.contamination_fraction)
                              if args.contamination_fraction else 0},
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(out / ("run_config_eval.json" if getattr(args, "eval_only", False) else "run_config.json"),
               meta)
    return cfg, task, out


# ----------------------------------------------------------------------
# Scores and metrics
# ----------------------------------------------------------------------

@torch.no_grad()
def collect(loader: DataLoader, fn: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
            device: torch.device, max_events: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Run ``fn`` over a loader; returns concatenated outputs + truth labels."""
    outs: Dict[str, List[np.ndarray]] = {}
    labels: List[np.ndarray] = []
    seen = 0
    for batch in loader:
        batch = to_device(batch, device)
        res = fn(batch)
        for k, v in res.items():
            outs.setdefault(k, []).append(v.detach().float().cpu().numpy())
        labels.append(batch["y"].argmax(-1).cpu().numpy())
        seen += len(labels[-1])
        if max_events is not None and seen >= max_events:
            break
    result = {k: np.concatenate(v)[:max_events] for k, v in outs.items()}
    result["label"] = np.concatenate(labels)[:max_events]
    return result


@torch.no_grad()
def knn_scores(bank: np.ndarray, queries: np.ndarray, ks: Sequence[int], device: torch.device,
               chunk: Optional[int] = None, exclude_self: bool = False) -> Dict[int, np.ndarray]:
    """Mean Euclidean distance to the k nearest bank points (jBOT 'mean' agg)."""
    kmax = max(ks) + int(exclude_self)
    if chunk is None:   # keep each (chunk x bank) distance block at ~2^31 floats max
        chunk = int(max(64, min(4096, 2 ** 31 // max(1, 4 * len(bank)))))
    b = torch.as_tensor(bank, dtype=torch.float32, device=device)
    b2 = (b * b).sum(1)
    out = {k: [] for k in ks}
    for i in range(0, len(queries), chunk):
        q = torch.as_tensor(queries[i:i + chunk], dtype=torch.float32, device=device)
        d2 = (q * q).sum(1, keepdim=True) + b2[None] - 2.0 * q @ b.T
        d = d2.clamp_min(0).topk(kmax, dim=1, largest=False).values.sqrt()
        if exclude_self:
            d = d[:, 1:]
        for k in ks:
            out[k].append(d[:, :k].mean(1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def mahalanobis_scores(bank: np.ndarray, queries: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    bank = bank.astype(np.float64)
    mu = bank.mean(0, keepdims=True)
    cov = np.cov(bank - mu, rowvar=False) + reg * np.eye(bank.shape[1])
    l = np.linalg.cholesky(cov)
    v = np.linalg.solve(l, (queries.astype(np.float64) - mu).T)
    return (v * v).sum(0)


def roc_metrics(bkg: np.ndarray, sig: np.ndarray, eff_b_floor: float = 1e-4) -> Dict[str, float]:
    """AUC, max SIC (eps_S / sqrt(eps_B) with eps_B >= floor), 1/eps_B at eps_S.

    A few non-finite scores (e.g. an infinite energy) count as maximally anomalous.
    If NO score is finite (a diverged model), every metric is NaN -- mapping them to
    a constant would report a silent AUC 0.5 / SIC 1.0 as if it were a result."""
    from sklearn.metrics import roc_auc_score, roc_curve

    y = np.concatenate([np.zeros(len(bkg)), np.ones(len(sig))])
    s = np.concatenate([bkg, sig]).astype(np.float64)
    finite = np.isfinite(s)
    if not finite.any():
        nan = float("nan")
        return {"auc": nan, "sic_max": nan, "rej_at_effs30": nan, "rej_at_effs50": nan}
    if not finite.all():
        s = np.where(finite, s, np.nanmax(s[finite]))
    auc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    floor = max(eff_b_floor, 1.0 / max(1, len(bkg)))
    ok = fpr >= floor
    sic = float(np.max(tpr[ok] / np.sqrt(fpr[ok]))) if ok.any() else float("nan")
    out = {"auc": auc, "sic_max": sic}
    for es in (0.3, 0.5):
        idx = np.searchsorted(tpr, es)
        eb = fpr[min(idx, len(fpr) - 1)]
        out[f"rej_at_effs{int(es * 100)}"] = float(1.0 / eb) if eb > 0 else float("inf")
    return out


def task_metrics(scores: Dict[str, np.ndarray], labels: np.ndarray, task: Task) -> Dict:
    """Metrics for every score, every task signal (and every non-bkg class)."""
    bkg_idx = [CLASSES.index(c) for c in task.backgrounds]
    is_bkg = np.isin(labels, bkg_idx)
    res: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, s in scores.items():
        res[name] = {}
        for c in CLASSES:
            if c in task.backgrounds:
                continue
            sig = labels == CLASSES.index(c)
            if sig.any() and is_bkg.any():
                res[name][SHORT[c]] = roc_metrics(s[is_bkg], s[sig])
        if task.signals:
            sig_all = np.isin(labels, [CLASSES.index(c) for c in task.signals])
            res[name]["all_signals"] = roc_metrics(s[is_bkg], s[sig_all])
    return res


# Training uses bf16 autocast; EVERY test-time forward pass and score is fp32 (weak-label
# classifier outputs can differ across jets by less than bf16 resolution -> constant scores).
EVAL_DTYPE = "fp32"


def finalize(out: Path, task: Task, scores: Dict[str, np.ndarray], labels: np.ndarray,
             extra: Optional[dict] = None, tag: str = "test") -> Dict:
    """Save metrics only (per-event scores are not cached; re-run the model to get them).
    Higher score == more anomalous."""
    metrics = {"task": task.to_dict(), "metrics": task_metrics(scores, labels, task),
               "eval_dtype": EVAL_DTYPE}
    # Diverged / degenerate scores: record and warn loudly instead of passing as results.
    health = {}
    for name, v in scores.items():
        v = np.asarray(v, dtype=np.float64)
        fin = np.isfinite(v)
        n_bad, constant = int((~fin).sum()), bool(fin.any() and np.ptp(v[fin]) == 0)
        if n_bad or constant:
            health[name] = {"nonfinite": n_bad, "total": int(v.size), "constant": constant}
            print(f"[finalize] WARNING score '{name}': {n_bad}/{v.size} non-finite"
                  f"{', constant over all finite jets' if constant else ''}", flush=True)
    if health:
        metrics["degenerate_scores"] = health
    if extra:
        metrics.update(extra)
    write_json(out / f"{tag}_metrics.json", metrics)
    _print_summary(metrics["metrics"])
    return metrics


def _print_summary(metrics: Dict) -> None:
    for name, per_sig in metrics.items():
        row = "  ".join(f"{s}:{m['auc']:.3f}" for s, m in per_sig.items())
        print(f"[metrics] {name:28s} AUC  {row}")


# ----------------------------------------------------------------------
# Frozen-representation evaluation shared by all SSL methods
# ----------------------------------------------------------------------

def evaluate_frozen_encoder(encode: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
                            particle_features: Sequence[str], cfg: DataConfig, task: Task,
                            out: Path, device: torch.device, *, ks: Sequence[int],
                            bank_size: int, batch_size: int = 1024, num_workers: int = 4,
                            extra_scores: Optional[Callable[[np.ndarray], Dict[str, np.ndarray]]] = None,
                            bank_segments: Optional[Sequence[JetClassSegment]] = None,
                            jet_features: Sequence[str] = ()) -> Dict:
    """kNN (mean of k NN distances) + Mahalanobis on frozen representations.

    The bank is drawn from the (possibly contaminated) training pool, i.e.
    exactly the data the method was allowed to see. ``extra_scores`` can add
    method-native scores computed from the test representations (e.g. the
    AnomalyCLR representation-AE). ``encode`` may return a dict of named
    representations; "rep" is the primary one (unprefixed score names, used by
    ``extra_scores``), every other name ``n`` gets ``n_knn30`` etc. (e.g. LeJEPA
    "cls" = pre-projector backbone embedding)."""
    bank_segs = list(bank_segments) if bank_segments is not None else \
        background_segments(cfg, task, "train", min(bank_size, cfg.n_train))
    enc = lambda b: as_rep_dict(encode(b))
    banks = collect(make_loader(bank_segs, particle_features, batch_size, shuffle=False,
                                num_workers=num_workers, jet_features=jet_features,
                                max_num_particles=cfg.max_num_particles),
                    enc, device)
    banks.pop("label", None)
    test = collect(make_loader(test_segments(cfg), particle_features, batch_size, shuffle=False,
                               num_workers=num_workers, jet_features=jet_features,
                               max_num_particles=cfg.max_num_particles), enc, device)
    labels = test["label"]
    scores: Dict[str, np.ndarray] = {}
    for name in [n for n in test if n != "label"]:
        b, reps = banks[name], test[name]
        pre = "" if name == "rep" else f"{name}_"
        for k, v in knn_scores(b, reps, ks, device).items():
            scores[f"{pre}knn{k}"] = v
        # l2-normalised variant (jBOT / contrastive methods live on the sphere)
        nb = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
        nt = reps / np.maximum(np.linalg.norm(reps, axis=1, keepdims=True), 1e-12)
        for k, v in knn_scores(nb, nt, ks, device).items():
            scores[f"{pre}knn{k}_l2"] = v
        scores[f"{pre}mahalanobis"] = mahalanobis_scores(b, reps)
        # jBOT notebook's single-Gaussian score: on the L2-normalised CLS, reg 1e-5
        scores[f"{pre}mahalanobis_l2"] = mahalanobis_scores(nb, nt, reg=1e-5)
    if extra_scores is not None:
        scores.update(extra_scores(test["rep"]))
    return finalize(out, task, scores, labels, extra={"bank_events": int(len(banks["rep"]))})


def as_rep_dict(r) -> Dict[str, torch.Tensor]:
    """Encoder output -> {name: (B, D)}; a bare tensor is the primary "rep"."""
    return dict(r) if isinstance(r, dict) else {"rep": r}


def linear_cwola_probe(encode: Callable[[Dict[str, torch.Tensor]], torch.Tensor],
                       particle_features: Sequence[str], cfg: DataConfig, task: Task,
                       out: Path, device: torch.device, *, fractions: Sequence[float],
                       seeds: Sequence[int] = (0,), batch_size: int = 1024,
                       num_workers: int = 4, n_mixture: Optional[int] = None,
                       probe_batch: int = 4096, lr: float = 1e-3) -> Dict:
    """Weakly supervised linear CWoLa on frozen representations (IAD style).

    mixture   = first half of the training pool (label 1) + K injected signal (label 1)
    reference = second half of the training pool (label 0)
    Representations are ZCA-whitened with reference statistics; a logistic
    regression is trained with ONE shuffled pass over all events (mixture +
    reference, each seen once; Adam, cosine decay to 0, batch ``probe_batch``)
    and the FINAL weights are used. By default the two halves are the full 5M +
    5M of the training pool, i.e. the same jets as IAD ParT / HL BDT. (Weak-label early stopping on a hold-out is noise at
    small eps and could keep the near-random initial weights.) Signal events never enter with their true
    label. Evaluated on the fixed test set (truth labels).

    Every named representation returned by ``encode`` is probed separately
    (each whitened with its own reference statistics; the same events and
    seeds). "rep" -> ``results``; any other name ``n`` (e.g. LeJEPA "cls", the
    pre-projector backbone embedding) -> ``results_by_rep[n]``."""
    enc = lambda b: as_rep_dict(encode(b))
    load = lambda segs: collect(make_loader(segs, particle_features, batch_size, shuffle=False,
                                            num_workers=num_workers,
                                            max_num_particles=cfg.max_num_particles), enc, device)
    # default: the FULL halves (exactly the IAD ParT / HL BDT split of the pool); an explicit
    # n_mixture caps each half (smoke tests)
    mix_bg, ref_bg = weak_halves(cfg, task, n_mixture)
    n_mix = sum(seg.num_events for seg in mix_bg)
    r_mix = load(mix_bg)
    r_mix.pop("label")
    r_ref = load(ref_bg)
    r_ref.pop("label")
    test = load(test_segments(cfg))
    labels = test.pop("label")
    names = list(r_ref)
    whiten = {}
    for n in names:
        # reference mean / covariance accumulated in float64 chunk-wise (5M x up to 1000-d)
        x = r_ref[n]
        mu = x.mean(0, dtype=np.float64)
        cov = np.zeros((x.shape[1], x.shape[1]))
        for i in range(0, len(x), 262_144):
            c = x[i:i + 262_144].astype(np.float64) - mu
            cov += c.T @ c
        cov = cov / max(1, len(x) - 1) + 1e-6 * np.eye(x.shape[1])
        evals, evecs = np.linalg.eigh(cov)
        w = (evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, 1e-12, None))) @ evecs.T).astype(np.float32)
        mu = mu.astype(np.float32)
        whiten[n] = (lambda r, mu=mu, w=w: _whiten_inplace(r, mu, w))
        r_mix[n], r_ref[n], test[n] = whiten[n](r_mix[n]), whiten[n](r_ref[n]), whiten[n](test[n])
    bkg = np.isin(labels, [CLASSES.index(c) for c in task.backgrounds])
    results: Dict[str, Dict] = {n: {} for n in names}
    for signal in task.signals:
        k_max = max(num_injected(n_mix, f) for f in fractions)
        for seed in seeds:
            inj = load(injected_segments(cfg, signal, k_max, "inject", seed)) if k_max else None
            for n in names:
                r_inj_all = whiten[n](inj[n]) if inj is not None else None
                for f in fractions:
                    k = num_injected(n_mix, f)
                    s = _fit_logreg(r_ref[n], r_mix[n], r_inj_all[:k] if k else None, test[n], device,
                                    batch=probe_batch, lr=lr, seed=seed)
                    m = roc_metrics(s[bkg], s[labels == CLASSES.index(signal)])
                    results[n].setdefault(SHORT[signal], {}).setdefault(f"{f:g}", []).append(
                        {"seed": seed, "num_injected": k, **m})
                    print(f"[cwola:{n}] {SHORT[signal]} eps={f:g} K={k} seed={seed} AUC={m['auc']:.4f}"
                          f" SIC={m['sic_max']:.2f}")
    payload = {"task": task.to_dict(), "n_mixture_background": n_mix, "eval_dtype": EVAL_DTYPE,
               "probe": f"single pass, batch {probe_batch}, Adam {lr:g} cosine", "results": results.pop("rep")}
    if results:
        payload["results_by_rep"] = results
    write_json(out / "cwola_metrics.json", payload)
    return payload


def _whiten_inplace(r: np.ndarray, mu: np.ndarray, w: np.ndarray, chunk: int = 262_144) -> np.ndarray:
    """(r - mu) @ w in float32, chunk-wise and in place (no full-size temporaries)."""
    r = np.ascontiguousarray(r, dtype=np.float32)
    for i in range(0, len(r), chunk):
        r[i:i + chunk] = (r[i:i + chunk] - mu) @ w
    return r


def _fit_logreg(ref: np.ndarray, mix_bkg: np.ndarray, inj: Optional[np.ndarray], test: np.ndarray,
                device: torch.device, *, batch: int, lr: float, seed: int) -> np.ndarray:
    """Logistic regression mixture (1) vs reference (0): ONE shuffled pass, every event once.

    Adam with cosine decay to 0 over the pass, class-balanced BCE, final weights.
    The representations stay in host memory (5M + 5M x up to 1000-d); only the
    current minibatch is moved to the GPU."""
    n_ref, n_mix, n_inj = len(ref), len(mix_bkg), (0 if inj is None else len(inj))
    n = n_ref + n_mix + n_inj
    perm = np.random.default_rng(seed).permutation(n)
    torch.manual_seed(seed)
    lin = torch.nn.Linear(ref.shape[1], 1).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr)
    n_steps = math.ceil(n / batch)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda t: 0.5 * (1 + math.cos(math.pi * min(t, n_steps) / n_steps)))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_ref / max(1, n_mix + n_inj), device=device))
    for i in range(0, n, batch):
        idx = perm[i:i + batch]
        parts, ys = [], []
        for arr, lo, hi, lab in ((ref, 0, n_ref, 0.0), (mix_bkg, n_ref, n_ref + n_mix, 1.0),
                                 (inj, n_ref + n_mix, n, 1.0)):
            sel = idx[(idx >= lo) & (idx < hi)] - lo
            if len(sel):
                parts.append(arr[np.sort(sel)])
                ys.append(np.full(len(sel), lab, dtype=np.float32))
        xb = torch.as_tensor(np.concatenate(parts), device=device)
        yb = torch.as_tensor(np.concatenate(ys), device=device)
        opt.zero_grad(set_to_none=True)
        lossf(lin(xb).squeeze(-1), yb).backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        return torch.cat([lin(torch.as_tensor(test[i:i + 262_144], device=device)).squeeze(-1).cpu()
                          for i in range(0, len(test), 262_144)]).numpy()


def parse_ints(text: str) -> List[int]:
    return [int(t) for t in str(text).split(",") if t.strip()]


def parse_floats(text: str) -> List[float]:
    return [float(t) for t in str(text).split(",") if t.strip()]
