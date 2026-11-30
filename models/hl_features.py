"""High-level (substructure) features and the BDT ensemble used for IAD.

Classifier: ``HGBClassifier`` of sk_cathode
(https://github.com/uhh-pd-ml/sk_cathode, MIT, itself following T. Finke,
M. Hein, G. Kasieczka, M. Krämer, A. Mück, P. Prangnell, T. Quadfasel,
M. Sommerhalder, "Back to the roots: tree-based algorithms for weakly
supervised anomaly detection", PRD 109, 034033 (2024), arXiv:2309.13111):
sklearn HistGradientBoostingClassifier (learning rate 0.1, 31 leaves),
class-balanced weights, early stopping on the validation loss with patience
10; settings of the paper (Sec. II.B / III.A): an ensemble of N = 50
independent BDTs with a randomised 50% train/validation split each, at most
200 iterations. max_bins = 127 as in the paper's own code (treebased_ad) and
sk_cathode (the paper text says 255). The sk_cathode demo uses N = 10, a 20%
split and 100 iterations.
The sk_cathode wrapper is re-implemented here because its ``fit`` calls
``self.model.fit(X, y)`` on the full X (including the validation split it
carves out, so early stopping monitors training data). Class balancing
(``class_weight="balanced"`` in sk_cathode's constructor) is reproduced via
per-sample weights.

Features (``feature_set``):
* "paper" (default): jet mass and N-subjettiness ratios, the single-jet
  analogue of the paper's feature sets (m_J, tau_{N,N-1}): m_SD, tau21,
  tau32, tau43 (JetClass stores the soft-drop mass and tau_1..tau_4).
* "extended": additionally the constituent multiplicity, PID counts, leading
  pT fraction, max |d0/sigma| and #(|d0/sigma| > 3) (13 features).
"""
from __future__ import annotations

import os
from typing import List, Sequence

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

HL_JET_FEATURES = ["jet_sdmass", "jet_tau21", "jet_tau32", "jet_tau43", "jet_nparticles_kept"]
HL_PARTICLE_FEATURES = ["part_ptrel", "d0_sig", "part_isChargedHadron", "part_isNeutralHadron",
                        "part_isPhoton", "part_isElectron", "part_isMuon"]
HL_PAPER_FEATURE_NAMES = ["jet_sdmass", "jet_tau21", "jet_tau32", "jet_tau43"]
HL_FEATURE_NAMES = HL_JET_FEATURES + [
    "n_charged_had", "n_neutral_had", "n_photon", "n_electron", "n_muon",
    "lead_ptrel", "max_abs_d0sig", "n_d0sig_gt3",
]


def hl_features(batch, feature_set: str = "paper") -> torch.Tensor:
    """"paper": m_SD, tau21, tau32, tau43. "extended": + multiplicities and
    track displacement."""
    if feature_set == "paper":
        return batch["jet"][:, :len(HL_PAPER_FEATURE_NAMES)].float()
    x, m = batch["x"].float(), batch["mask"].float()
    counts = (x[..., 2:7] * m[..., None]).sum(1)
    lead = (x[..., 0] * m).amax(1, keepdim=True)
    d0 = (x[..., 1].abs() * m)
    return torch.cat([batch["jet"].float(), counts, lead, d0.amax(1, keepdim=True),
                      (d0 > 3).float().sum(1, keepdim=True)], dim=1)


class HGBClassifier:
    def __init__(self, max_bins=127, patience=10, max_iters=200, val_split=0.5,
                 seed=0, use_class_weights=True):
        self.max_bins, self.patience, self.max_iters = max_bins, patience, max_iters
        self.val_split, self.seed, self.use_class_weights = val_split, seed, use_class_weights
        self.model = None

    def fit(self, X, y):
        Xt, Xv, yt, yv = train_test_split(X, y, test_size=self.val_split, shuffle=True,
                                          random_state=self.seed, stratify=y)
        wt = wv = None
        if self.use_class_weights:
            cw = class_weight.compute_class_weight("balanced", classes=np.unique(yt), y=yt)
            wt = np.where(yt == 1, cw[1], cw[0])
            cwv = class_weight.compute_class_weight("balanced", classes=np.unique(yv), y=yv)
            wv = np.where(yv == 1, cwv[1], cwv[0])
        model = HistGradientBoostingClassifier(max_bins=self.max_bins, max_iter=1,
                                               early_stopping=False, warm_start=True,
                                               random_state=self.seed)
        best, best_model, since = np.inf, None, 0
        import copy
        for it in range(self.max_iters):
            model.max_iter = it + 1
            model.fit(Xt, yt, sample_weight=wt)
            vl = log_loss(yv, model.predict_proba(Xv)[:, 1], sample_weight=wv)
            if vl < best - 1e-7:
                best, best_model, since = vl, copy.deepcopy(model), 0
            else:
                since += 1
                if since >= self.patience:
                    break
        self.model = best_model
        self.best_val_loss = best
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


def _fit_one(model: "HGBClassifier", X, y) -> "HGBClassifier":
    return model.fit(X, y)


class HGBEnsemble:
    """N independently seeded HGB classifiers, averaged.

    ``n_jobs`` > 1 fits the members in parallel worker processes (joblib loky;
    each worker gets ``cpu_count // n_jobs`` OpenMP threads). With only a
    handful of HL features sklearn's histogram building parallelises over
    features, so ensemble-level parallelism is what uses many cores. Members
    are seeded individually, so the result does not depend on ``n_jobs``.
    Default: ``$SLURM_CPUS_PER_TASK // 4`` workers (1 when unset)."""

    def __init__(self, n_models: int = 50, seed: int = 0, n_jobs: int | None = None, **kw):
        self.models: List[HGBClassifier] = [HGBClassifier(seed=seed * 1000 + i, **kw)
                                            for i in range(n_models)]
        if n_jobs is None:
            n_jobs = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "4")) // 4)
        self.n_jobs = int(n_jobs)

    def fit(self, X, y):
        if self.n_jobs > 1:
            from joblib import Parallel, delayed
            self.models = Parallel(n_jobs=self.n_jobs, backend="loky")(
                delayed(_fit_one)(m, X, y) for m in self.models)
        else:
            for m in self.models:
                m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)
