# Rectangle in (deta, dphi): eta grows rightward, phi grows upward.
# Bounds are inclusive; the lower-right corner is (0.4, -0.4).
FQCD_RECT_TOP_LEFT = (-0.85, 0.0)
FQCD_RECT_ETA_LENGTH = 1.25
FQCD_RECT_PHI_LENGTH = 0.4

import numpy as np
import awkward as ak
import uproot
import vector
vector.register_awkward()


def read_file(
        filepath,
        max_num_particles=128,
        particle_features=['part_pt', 'part_eta', 'part_phi', 'part_energy'],
        jet_features=['jet_pt', 'jet_eta', 'jet_phi', 'jet_energy'],
        labels=['label_QCD', 'label_Hbb', 'label_Hcc', 'label_Hgg', 'label_H4q',
                'label_Hqql', 'label_Zqq', 'label_Wqq', 'label_Tbqq', 'label_Tbl'],
        entry_start=None,
        entry_stop=None):
    """Loads a single file from the JetClass dataset.

    ``entry_start``/``entry_stop`` optionally restrict reading to a contiguous
    event range (uproot reads only the overlapping baskets). Only the branches
    needed for the requested outputs are read; the truth-level ``aux_*``
    branches are never touched.

    **Arguments**

    - **filepath** : _str_
        - Path to the ROOT data file.
    - **max_num_particles** : _int_
        - The maximum number of particles to load for each jet. 
        Jets with fewer particles will be zero-padded, 
        and jets with more particles will be truncated.
    - **particle_features** : _List[str]_
        - A list of particle-level features to be loaded. 
        The available particle-level features are:
            - part_px
            - part_py
            - part_pz
            - part_energy
            - part_pt
            - part_eta
            - part_phi
            - part_deta: np.where(jet_eta>0, part_eta-jet_p4, -(part_eta-jet_p4))
            - part_dphi: delta_phi(part_phi, jet_phi)
            - part_d0val
            - part_d0err
            - part_dzval
            - part_dzerr
            - part_charge
            - part_isChargedHadron
            - part_isNeutralHadron
            - part_isPhoton
            - part_isElectron
            - part_isMuon
    - **jet_features** : _List[str]_
        - A list of jet-level features to be loaded. 
        The available jet-level features are:
            - jet_pt
            - jet_eta
            - jet_phi
            - jet_energy
            - jet_nparticles
            - jet_sdmass
            - jet_tau1
            - jet_tau2
            - jet_tau3
            - jet_tau4
    - **labels** : _List[str]_
        - A list of truth labels to be loaded. 
        The available label names are:
            - label_QCD
            - label_Hbb
            - label_Hcc
            - label_Hgg
            - label_H4q
            - label_Hqql
            - label_Zqq
            - label_Wqq
            - label_Tbqq
            - label_Tbl

    **Returns**

    - x_particles(_3-d numpy.ndarray_), x_jets(_2-d numpy.ndarray_), y(_2-d numpy.ndarray_)
        - `x_particles`: a zero-padded numpy array of particle-level features 
                         in the shape `(num_jets, num_particle_features, max_num_particles)`.
        - `x_jets`: a numpy array of jet-level features
                    in the shape `(num_jets, num_jet_features)`.
        - `y`: a one-hot encoded numpy array of the truth lables
               in the shape `(num_jets, num_classes)`.
    """

    def _pad(a, maxlen, value=0, dtype='float32'):
        if isinstance(a, np.ndarray) and a.ndim >= 2 and a.shape[1] == maxlen:
            return a
        elif isinstance(a, ak.Array):
            if a.ndim == 1:
                a = ak.unflatten(a, 1)
            a = ak.fill_none(ak.pad_none(a, maxlen, clip=True), value)
            return ak.values_astype(a, dtype)
        else:
            x = (np.ones((len(a), maxlen)) * value).astype(dtype)
            for idx, s in enumerate(a):
                if not len(s):
                    continue
                trunc = s[:maxlen].astype(dtype)
                x[idx, :len(trunc)] = trunc
            return x

    derived = {'part_pt', 'part_eta', 'part_phi'}
    branches = sorted(
        {'part_px', 'part_py', 'part_pz', 'part_energy'}
        | (set(particle_features) - derived)
        | set(jet_features)
        | set(labels)
    )
    table = uproot.open(filepath)['tree'].arrays(
        branches, entry_start=entry_start, entry_stop=entry_stop)

    p4 = vector.zip({'px': table['part_px'],
                     'py': table['part_py'],
                     'pz': table['part_pz'],
                     'energy': table['part_energy']})
    table['part_pt'] = p4.pt
    table['part_eta'] = p4.eta
    table['part_phi'] = p4.phi

    x_particles = np.stack([ak.to_numpy(_pad(table[n], maxlen=max_num_particles)) for n in particle_features], axis=1)
    x_jets = np.stack([ak.to_numpy(table[n]).astype('float32') for n in jet_features], axis=1)
    y = np.stack([ak.to_numpy(table[n]).astype('int') for n in labels], axis=1)

    return x_particles, x_jets, y


# Streaming dataset implementation used by LeJEPA training.
import os
import random
from glob import glob
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import IterableDataset, get_worker_info


###########################################

# NOTE:
# PARTICLE_FEATURES and BATCH_NORMALIZED_FEATURES are available to change
# to customize the features seen by the model. 
# Do not change other MACROS unless you are changing the data pipeline.
# The first four entries are a strict four-momentum contract used by the 
# ParticleTransformer.

PARTICLE_FEATURES = [
    "part_px",
    "part_py",
    "part_pz",
    "part_energy",
    "part_pt",
    "log_pt_fraction",
    "part_deta",
    "part_dphi",
    "d0_sig",
    "dz_sig",
    "part_charge",
    "part_isChargedHadron",
    "part_isNeutralHadron",
    "part_isPhoton",
    "part_isElectron",
    "part_isMuon",
]

BATCH_NORMALIZED_FEATURES = [
    "log_pt_fraction",
    "d0_sig",
    "dz_sig",
]

###########################################

JETCLASS_ROOT_LABELS = [
    "label_QCD",
    "label_Hbb",
    "label_Hcc",
    "label_Hgg",
    "label_H4q",
    "label_Hqql",
    "label_Zqq",
    "label_Wqq",
    "label_Tbqq",
    "label_Tbl",
]

# Append synthetic classes so existing physical class indices stay stable.
JETCLASS_LABELS = JETCLASS_ROOT_LABELS + ["label_fQCD"]

AVAILABLE_PARTICLE_FEATURES = [
    "part_px",
    "part_py",
    "part_pz",
    "part_energy",
    "part_pt",
    "log_pt_fraction",
    "part_deta",
    "part_dphi",
    "d0_sig",
    "dz_sig",
    "part_charge",
    "part_isChargedHadron",
    "part_isNeutralHadron",
    "part_isPhoton",
    "part_isElectron",
    "part_isMuon",
    # Extra features used by the cross-model benchmark (benchmark/). They are
    # opt-in: the default PARTICLE_FEATURES above are unchanged.
    "part_ptrel",
    "part_pt_abs",
    "part_pt_log",
    "part_e_log",
    "part_logptrel",
    "part_logerel",
    "part_deltaR",
    "part_d0",
    "part_d0err",
    "part_dz",
    "part_dzerr",
    "part_mask",
]

# Human-readable definitions; valid particles only (padding is always 0).
FEATURE_DEFINITIONS = {
    "part_px": "raw ROOT px [GeV]",
    "part_py": "raw ROOT py [GeV]",
    "part_pz": "raw ROOT pz [GeV]",
    "part_energy": "raw ROOT energy [GeV]",
    "part_pt": "LEGACY NAME: pt / jet_pt (pT fraction, not GeV)",
    "part_ptrel": "pt / jet_pt",
    "part_pt_abs": "pt [GeV]",
    "log_pt_fraction": "log(pt / jet_pt)",
    "part_logptrel": "log(pt / jet_pt) (official ParT name)",
    "part_pt_log": "log(pt [GeV])",
    "part_e_log": "log(E [GeV])",
    "part_logerel": "log(E / jet_E)",
    "part_deta": "ROOT branch: sign(jet_eta) * (eta - jet_eta)",
    "part_dphi": "ROOT branch: wrapped phi - jet_phi",
    "part_deltaR": "hypot(part_deta, part_dphi) (~0.5% of constituents have > 0.8)",
    "d0_sig": "clip(d0val / d0err, -20, 20); 0 for neutrals (d0err = 0)",
    "dz_sig": "clip(dzval / dzerr, -20, 20); 0 for neutrals",
    "part_d0": "tanh(d0val) (official ParT)",
    "part_d0err": "raw d0err (0 for neutrals)",
    "part_dz": "tanh(dzval) (official ParT)",
    "part_dzerr": "raw dzerr (0 for neutrals)",
    "part_charge": "electric charge",
    "part_isChargedHadron": "PID one-hot",
    "part_isNeutralHadron": "PID one-hot",
    "part_isPhoton": "PID one-hot",
    "part_isElectron": "PID one-hot",
    "part_isMuon": "PID one-hot",
    "part_mask": "1 for valid particles",
}

# Jet-level features that the shared loader can return next to particles.
# ``jet_eta``/``jet_phi`` are deliberately available but NOT recommended as
# model inputs: the WToQQ sample has a visibly different |eta| distribution.
AVAILABLE_JET_FEATURES = [
    "jet_pt",
    "jet_eta",
    "jet_phi",
    "jet_energy",
    "jet_nparticles",
    "jet_sdmass",
    "jet_tau1",
    "jet_tau2",
    "jet_tau3",
    "jet_tau4",
    "jet_tau21",
    "jet_tau32",
    "jet_tau43",
    "jet_nparticles_kept",
]
_JET_RATIO_FEATURES = {
    "jet_tau21": ("jet_tau2", "jet_tau1"),
    "jet_tau32": ("jet_tau3", "jet_tau2"),
    "jet_tau43": ("jet_tau4", "jet_tau3"),
}
_JET_FEATURE_SOURCES = {
    **{name: pair for name, pair in _JET_RATIO_FEATURES.items()},
    "jet_nparticles_kept": (),
}

# Actual ROOT branches needed to construct the model features above.
RAW_PARTICLE_FEATURES = [
    "part_px",
    "part_py",
    "part_pz",
    "part_energy",
    "part_pt",
    "part_deta",
    "part_dphi",
    "part_d0val",
    "part_d0err",
    "part_dzval",
    "part_dzerr",
    "part_charge",
    "part_isChargedHadron",
    "part_isNeutralHadron",
    "part_isPhoton",
    "part_isElectron",
    "part_isMuon",
]

# Jet-level features are not model inputs. They are loaded only for event
# quality cuts and to convert absolute particle pt into a per-jet pt fraction.
REQUIRED_JET_FEATURES = [
    "jet_pt",
    "jet_eta",
    "jet_phi",
    "jet_energy",
]

LABEL_TO_FILE_PREFIX = {
    "label_QCD": "ZJetsToNuNu",
    "label_fQCD": "ZJetsToNuNu",
    "label_Hbb": "HToBB",
    "label_Hcc": "HToCC",
    "label_Hgg": "HToGG",
    "label_H4q": "HToWW4Q",
    "label_Hqql": "HToWW2Q1L",
    "label_Zqq": "ZToQQ",
    "label_Wqq": "WToQQ",
    "label_Tbqq": "TTBar",
    "label_Tbl": "TTBarLep",
}


def validate_requested_labels(labels: Sequence[str]) -> None:
    """Fail early on typos instead of silently loading the wrong physics sample."""

    unknown = sorted(set(labels) - set(JETCLASS_LABELS))
    if unknown:
        raise ValueError(
            f"Unknown JetClass labels: {unknown}. Available labels: {JETCLASS_LABELS}"
        )


def discover_jetclass_files(
    split_dir: str,
    labels: Sequence[str],
) -> List[str]:
    """Return all ROOT shards belonging to the requested JetClass labels."""

    files: List[str] = []
    for label in labels:
        prefix = LABEL_TO_FILE_PREFIX[label]
        matches = sorted(glob(os.path.join(split_dir, f"{prefix}_*.root")))
        if not matches:
            raise FileNotFoundError(
                f"No ROOT files found for {label} with prefix {prefix!r} in {split_dir}."
            )
        files.extend(matches)
    return files



class JetClassIterableDataset(IterableDataset):
    """
    Stream JetClass ROOT shards lazily with class-stratified shard mixing.

    Training behavior:
        - Files are grouped by label.
        - Each label is independently sharded across all DDP ranks and workers.
        - Each label maintains its own active shard pool.
        - Events are yielded according to a shuffled balanced label cycle.
        - When one shard is exhausted, it is replaced only by another shard
          from the same label.

    This avoids long class-composition blocks caused by using a single shared
    active shard pool containing class-pure ROOT files.

    Evaluation behavior:
        - If shuffle_files=False, files and events are read deterministically.
        - Labels are still interleaved to avoid exhausting one class before
          moving to the next.
    """

    def __init__(
        self,
        split_dir: str,
        labels_to_load: Sequence[str],
        particle_features: Sequence[str],
        max_num_particles: int,
        max_events: Optional[int] = None,
        shuffle_files: bool = False,
        shuffle_active_shards: int = 1,
        infinite: bool = False,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ):
        super().__init__()

        validate_requested_labels(labels_to_load)

        if len(labels_to_load) == 0:
            raise ValueError("labels_to_load must contain at least one label.")

        self.split_dir = split_dir
        self.labels_to_load = list(labels_to_load)
        self.particle_features = list(particle_features)
        if not self.particle_features:
            raise ValueError("particle_features must contain at least one feature.")
        if len(set(self.particle_features)) != len(self.particle_features):
            raise ValueError(
                f"particle_features contains duplicates: {self.particle_features}"
            )
        unknown_features = sorted(
            set(self.particle_features) - set(AVAILABLE_PARTICLE_FEATURES)
        )
        if unknown_features:
            raise ValueError(
                f"Unsupported JetClass particle features: {unknown_features}. "
                f"Available features are {AVAILABLE_PARTICLE_FEATURES}."
            )
        self.feature_names = list(self.particle_features)
        self.batch_normalized_feature_names = [
            name for name in BATCH_NORMALIZED_FEATURES
            if name in self.particle_features
        ]
        self.max_num_particles = int(max_num_particles)
        self.max_events = max_events
        self.shuffle_files = bool(shuffle_files)
        self.shuffle_active_shards = max(
            len(self.labels_to_load),
            int(shuffle_active_shards),
        )
        self.infinite = bool(infinite)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)

        # Keep this for compatibility / diagnostics, although __iter__ rebuilds
        # the per-label file lists explicitly.
        self.filepaths = discover_jetclass_files(
            split_dir,
            self.labels_to_load,
        )

    def __iter__(self):
        worker_info = get_worker_info()

        local_worker_id = (
            0 if worker_info is None else worker_info.id
        )
        local_num_workers = (
            1 if worker_info is None else worker_info.num_workers
        )

        global_worker_id = (
            self.rank * local_num_workers
            + local_worker_id
        )
        global_num_workers = (
            self.world_size * local_num_workers
        )

        # -------------------------------------------------------------
        # Build and shard file lists independently for every label.
        # -------------------------------------------------------------

        worker_files_by_label: Dict[str, List[str]] = {}

        for label in self.labels_to_load:
            prefix = LABEL_TO_FILE_PREFIX[label]

            label_files = sorted(
                glob(
                    os.path.join(
                        self.split_dir,
                        f"{prefix}_*.root",
                    )
                )
            )

            if len(label_files) == 0:
                raise RuntimeError(
                    f"No ROOT shards found for label {label!r} "
                    f"in {self.split_dir!r}."
                )

            worker_label_files = label_files[
                global_worker_id::global_num_workers
            ]

            if len(worker_label_files) == 0:
                raise RuntimeError(
                    "This rank/worker received no ROOT shards for one label. "
                    f"label={label!r}, "
                    f"global_worker_id={global_worker_id}, "
                    f"global_num_workers={global_num_workers}, "
                    f"num_label_files={len(label_files)}. "
                    "Reduce the total number of workers or provide more shards."
                )

            worker_files_by_label[label] = worker_label_files

        # Split max_events approximately evenly across all workers.
        worker_quota: Optional[int] = None

        if self.max_events is not None:
            base = self.max_events // global_num_workers
            remainder = self.max_events % global_num_workers

            worker_quota = (
                base
                + int(global_worker_id < remainder)
            )

        # Divide active-shard budget across labels.
        #
        # Example:
        #   3 labels, shuffle_active_shards=3 -> 1 shard per label
        #   3 labels, shuffle_active_shards=6 -> 2 shards per label
        num_labels = len(self.labels_to_load)

        base_active_per_label = (
            self.shuffle_active_shards // num_labels
        )
        active_remainder = (
            self.shuffle_active_shards % num_labels
        )

        active_budget_by_label = {
            label: (
                base_active_per_label
                + int(label_idx < active_remainder)
            )
            for label_idx, label in enumerate(self.labels_to_load)
        }

        pass_index = 0

        while True:
            rng = random.Random(
                self.seed
                + 9176 * global_worker_id
                + 104729 * pass_index
            )

            files_by_label: Dict[str, List[str]] = {
                label: list(files)
                for label, files in worker_files_by_label.items()
            }

            if self.shuffle_files:
                for label in self.labels_to_load:
                    rng.shuffle(files_by_label[label])

            yielded = 0

            # =========================================================
            # Deterministic finite evaluation
            # =========================================================

            if not self.shuffle_files:
                loaded_by_label: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {}

                for label in self.labels_to_load:
                    label_events: List[Tuple[torch.Tensor, torch.Tensor]] = []

                    for filepath in files_by_label[label]:
                        x_particles, y = (
                            load_and_preprocess_jetclass_file(
                                filepath=filepath,
                                particle_features=self.particle_features,
                                max_num_particles=self.max_num_particles,
                                label_name=label,
                            )
                        )

                        label_events.extend(
                            (
                                torch.from_numpy(event_x.copy()),
                                torch.from_numpy(event_y.copy()),
                            )
                            for event_x, event_y in zip(x_particles, y)
                        )

                    loaded_by_label[label] = label_events

                cursors = {
                    label: 0
                    for label in self.labels_to_load
                }

                # Deterministic round-robin over labels.
                while True:
                    made_progress = False

                    for label in self.labels_to_load:
                        cursor = cursors[label]
                        events = loaded_by_label[label]

                        if cursor >= len(events):
                            continue

                        if (
                            worker_quota is not None
                            and yielded >= worker_quota
                        ):
                            break

                        yield events[cursor]

                        cursors[label] += 1
                        yielded += 1
                        made_progress = True

                    if (
                        worker_quota is not None
                        and yielded >= worker_quota
                    ):
                        break

                    if not made_progress:
                        break

            # =========================================================
            # Class-balanced shuffled training stream
            # =========================================================

            else:
                file_iters_by_label = {
                    label: iter(files_by_label[label])
                    for label in self.labels_to_load
                }

                active_by_label: Dict[str, List[Dict[str, object]]] = {
                    label: []
                    for label in self.labels_to_load
                }

                def load_next_shard(label: str):
                    try:
                        filepath = next(
                            file_iters_by_label[label]
                        )
                    except StopIteration:
                        return None

                    x_particles, y = (
                        load_and_preprocess_jetclass_file(
                            filepath=filepath,
                            particle_features=self.particle_features,
                            max_num_particles=self.max_num_particles,
                            eps=1e-8,
                            label_name=label,
                        )
                    )

                    order = np.arange(
                        len(x_particles),
                        dtype=np.int64,
                    )

                    np.random.default_rng(
                        rng.randrange(2**32)
                    ).shuffle(order)

                    return {
                        "x": x_particles,
                        "y": y,
                        "order": order,
                        "cursor": 0,
                        "filepath": filepath,
                    }

                # Initialize one independent active pool per label.
                for label in self.labels_to_load:
                    budget = active_budget_by_label[label]

                    for _ in range(
                        min(
                            budget,
                            len(files_by_label[label]),
                        )
                    ):
                        shard = load_next_shard(label)

                        if shard is not None:
                            active_by_label[label].append(shard)

                # Labels that currently still have available active shards.
                available_labels = [
                    label
                    for label in self.labels_to_load
                    if len(active_by_label[label]) > 0
                ]

                while available_labels:
                    if (
                        worker_quota is not None
                        and yielded >= worker_quota
                    ):
                        break

                    # Balanced cycle:
                    # every cycle contains each currently available label once,
                    # but the ordering of labels inside the cycle is random.
                    label_cycle = list(available_labels)
                    rng.shuffle(label_cycle)

                    for label in label_cycle:
                        if (
                            worker_quota is not None
                            and yielded >= worker_quota
                        ):
                            break

                        active_label_shards = active_by_label[label]

                        if len(active_label_shards) == 0:
                            continue

                        shard_idx = rng.randrange(
                            len(active_label_shards)
                        )
                        shard = active_label_shards[shard_idx]

                        cursor = int(shard["cursor"])
                        order = shard["order"]

                        event_idx = int(order[cursor])
                        shard["cursor"] = cursor + 1

                        x_particles = shard["x"]
                        y = shard["y"]

                        yield (
                            torch.from_numpy(
                                x_particles[event_idx].copy()
                            ),
                            torch.from_numpy(
                                y[event_idx].copy()
                            ),
                        )

                        yielded += 1

                        # Replace exhausted shard only with a new shard
                        # from the same label.
                        if shard["cursor"] >= len(order):
                            active_label_shards.pop(shard_idx)
                            del shard
                            del x_particles
                            del y
                            del order
                            
                            replacement = load_next_shard(label)

                            if replacement is not None:
                                active_label_shards.append(replacement)

                    available_labels = [
                        label
                        for label in self.labels_to_load
                        if len(active_by_label[label]) > 0
                    ]

            if not self.infinite:
                break

            if yielded == 0:
                raise RuntimeError(
                    "Infinite JetClass stream completed a pass "
                    "without yielding any events. "
                    f"global_worker_id={global_worker_id}, "
                    f"global_num_workers={global_num_workers}."
                )

            pass_index += 1
            
            
def load_jetclass_arrays(
    filepath: str,
    particle_features: Sequence[str],
    max_num_particles: int,
    eps: float = 1e-8,
    label_name: Optional[str] = None,
    jet_features: Sequence[str] = (),
    entry_start: Optional[int] = None,
    entry_stop: Optional[int] = None,
    dr_cut: bool = False,
) -> Dict[str, np.ndarray]:
    """Shared JetClass preprocessing core used by every training pipeline.

    Returns a dict with
        ``x``   (num_jets, max_num_particles, len(particle_features)) float32,
        ``y``   (num_jets, len(JETCLASS_LABELS)) float32 one-hot,
        ``jet`` (num_jets, len(jet_features)) float32 (only if requested),
        ``mask`` (num_jets, max_num_particles) bool, True for VALID particles.

    Event-level selection (identical for every model): jet_pt > 0,
    jet_energy > 0, |jet_eta| <= 2.5 (never fires on JetClass). Particle-level
    selection: pt > 0, E > 0 only -- by default NO Delta R cut, so every model
    sees exactly the constituents of the official ParT/weaver pipeline.
    ``dr_cut=True`` additionally drops constituents with Delta R(particle, jet
    axis) >= 0.8 (~0.5% of constituents, 12-23% of jets; legacy behaviour of
    runs made before 2026-11-29). Particles are kept in the ROOT order, which
    is pT-descending; the first ``max_num_particles`` are read before any cut,
    and padded/removed slots are zero.

    Feature conventions (see FEATURE_DEFINITIONS for the full list):
        * ``part_deta`` is the JetClass branch, i.e. sign(jet_eta) * (eta -
          jet_eta) (a parity flip for jets with jet_eta < 0); ``part_dphi``
          is the wrapped azimuthal difference.
        * ``part_pt`` is kept for backwards compatibility and is the pT
          FRACTION pt/jet_pt (same as ``part_ptrel``); ``part_pt_abs`` is in GeV.
    """

    if label_name is not None:
        validate_requested_labels([label_name])
    requested = list(particle_features)
    unknown = sorted(set(requested) - set(AVAILABLE_PARTICLE_FEATURES))
    if unknown:
        raise ValueError(
            f"Unsupported model particle features: {unknown}. "
            f"Available features are {AVAILABLE_PARTICLE_FEATURES}."
        )
    jet_features = list(jet_features)
    unknown_jet = sorted(set(jet_features) - set(AVAILABLE_JET_FEATURES))
    if unknown_jet:
        raise ValueError(
            f"Unsupported jet features: {unknown_jet}. "
            f"Available jet features are {AVAILABLE_JET_FEATURES}."
        )

    loaded_particle_features = list(RAW_PARTICLE_FEATURES)
    feature_index = {
        name: i for i, name in enumerate(loaded_particle_features)
    }
    raw_jet_features = list(REQUIRED_JET_FEATURES)
    for name in jet_features:
        for source in _JET_FEATURE_SOURCES.get(name, (name,)):
            if source not in raw_jet_features:
                raw_jet_features.append(source)
    jet_index = {name: i for i, name in enumerate(raw_jet_features)}

    x_particles, x_jets, y = read_file(
        filepath,
        max_num_particles=max_num_particles,
        particle_features=loaded_particle_features,
        jet_features=raw_jet_features,
        labels=JETCLASS_ROOT_LABELS,
        entry_start=entry_start,
        entry_stop=entry_stop,
    )

    x_particles = np.transpose(x_particles, (0, 2, 1)).astype(
        np.float32,
        copy=False,
    )
    x_jets = np.asarray(x_jets, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    # Synthetic labels never reach read_file / ROOT branch lookup.
    y = np.pad(y, ((0, 0), (0, len(JETCLASS_LABELS) - y.shape[1])))
    if label_name == "label_fQCD":
        if not np.all(y[:, JETCLASS_ROOT_LABELS.index("label_QCD")] == 1):
            raise ValueError("label_fQCD must be constructed from a QCD shard.")
        y[:] = 0.0
        y[:, JETCLASS_LABELS.index("label_fQCD")] = 1.0

    jet_pt = x_jets[:, jet_index["jet_pt"]]
    jet_eta = x_jets[:, jet_index["jet_eta"]]
    jet_energy = x_jets[:, jet_index["jet_energy"]]
    valid_jets = (
        (jet_pt > 0)
        & (jet_energy > 0)
        & (jet_eta >= -2.5)
        & (jet_eta <= 2.5)
    )

    x_particles = x_particles[valid_jets]
    y = y[valid_jets]
    x_jets = x_jets[valid_jets]
    jet_pt = jet_pt[valid_jets]
    jet_energy = jet_energy[valid_jets]

    part_pt = x_particles[..., feature_index["part_pt"]]
    part_energy = x_particles[..., feature_index["part_energy"]]
    part_deta = x_particles[..., feature_index["part_deta"]]
    part_dphi = x_particles[..., feature_index["part_dphi"]]
    delta_r = np.sqrt(np.square(part_deta) + np.square(part_dphi))

    valid_particles = (
        (part_pt > 0)
        & (part_energy > 0)
        & ((delta_r < 0.8) if dr_cut else True)
    )

    if label_name == "label_fQCD":
        eta_left, phi_top = FQCD_RECT_TOP_LEFT
        inside_rectangle = (
            (part_deta >= eta_left)
            & (part_deta <= eta_left + FQCD_RECT_ETA_LENGTH)
            & (part_dphi >= phi_top - FQCD_RECT_PHI_LENGTH)
            & (part_dphi <= phi_top)
        )
        valid_particles &= ~inside_rectangle

    # Raw invalid rows are zeroed before derived quantities are exported.
    x_particles[~valid_particles] = 0.0

    safe_jet_pt = np.where(jet_pt > 0, jet_pt, 1.0).astype(np.float32)
    safe_jet_energy = np.where(jet_energy > 0, jet_energy, 1.0).astype(np.float32)
    pt_abs = x_particles[..., feature_index["part_pt"]]
    pt_fraction = (pt_abs / safe_jet_pt[:, None]).astype(np.float32, copy=False)
    pt_fraction[~valid_particles] = 0.0

    def _masked_log(values: np.ndarray) -> np.ndarray:
        out = np.zeros_like(values, dtype=np.float32)
        out[valid_particles] = np.log(np.clip(values[valid_particles], eps, None))
        return out

    log_pt_fraction = _masked_log(pt_fraction)

    d0val = x_particles[..., feature_index["part_d0val"]]
    d0err = x_particles[..., feature_index["part_d0err"]]
    dzval = x_particles[..., feature_index["part_dzval"]]
    dzerr = x_particles[..., feature_index["part_dzerr"]]

    d0_sig = np.zeros_like(pt_fraction, dtype=np.float32)
    dz_sig = np.zeros_like(pt_fraction, dtype=np.float32)
    d0_sig[valid_particles] = np.clip(
        d0val[valid_particles] / np.clip(d0err[valid_particles], eps, None),
        -20.0,
        20.0,
    )
    dz_sig[valid_particles] = np.clip(
        dzval[valid_particles] / np.clip(dzerr[valid_particles], eps, None),
        -20.0,
        20.0,
    )

    feature_arrays: Dict[str, np.ndarray] = {
        name: x_particles[..., index]
        for name, index in feature_index.items()
        if name not in {
            "part_pt",
            "part_d0val",
            "part_d0err",
            "part_dzval",
            "part_dzerr",
        }
    }
    zero = np.zeros_like(pt_fraction, dtype=np.float32)
    feature_arrays.update(
        {
            "part_pt": pt_fraction,
            "part_ptrel": pt_fraction,
            "log_pt_fraction": log_pt_fraction,
            "part_logptrel": log_pt_fraction,
            "d0_sig": d0_sig,
            "dz_sig": dz_sig,
        }
    )
    # Lazily computed extra features (only what was requested).
    lazy = {
        "part_pt_abs": lambda: pt_abs,
        "part_pt_log": lambda: _masked_log(pt_abs),
        "part_e_log": lambda: _masked_log(part_energy),
        "part_logerel": lambda: _masked_log(part_energy / safe_jet_energy[:, None]),
        "part_deltaR": lambda: np.where(valid_particles, delta_r, zero).astype(np.float32),
        "part_d0": lambda: np.where(valid_particles, np.tanh(d0val), zero).astype(np.float32),
        "part_d0err": lambda: np.where(valid_particles, d0err, zero).astype(np.float32),
        "part_dz": lambda: np.where(valid_particles, np.tanh(dzval), zero).astype(np.float32),
        "part_dzerr": lambda: np.where(valid_particles, dzerr, zero).astype(np.float32),
        "part_mask": lambda: valid_particles.astype(np.float32),
    }
    for name in requested:
        if name not in feature_arrays:
            feature_arrays[name] = lazy[name]()

    output = np.stack(
        [feature_arrays[name] for name in requested],
        axis=-1,
    ).astype(np.float32, copy=False)
    output[~valid_particles] = 0.0

    result: Dict[str, np.ndarray] = {
        "x": np.ascontiguousarray(output, dtype=np.float32),
        "y": np.ascontiguousarray(y, dtype=np.float32),
        "mask": np.ascontiguousarray(valid_particles),
    }
    if jet_features:
        def _jet(name: str) -> np.ndarray:
            if name == "jet_nparticles_kept":
                return valid_particles.sum(axis=1).astype(np.float32)
            if name in _JET_RATIO_FEATURES:
                numerator, denominator = _JET_RATIO_FEATURES[name]
                num = x_jets[:, jet_index[numerator]]
                den = x_jets[:, jet_index[denominator]]
                return np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0).astype(np.float32)
            return x_jets[:, jet_index[name]]

        result["jet"] = np.ascontiguousarray(
            np.stack([_jet(name) for name in jet_features], axis=-1), dtype=np.float32
        )
    return result


def load_and_preprocess_jetclass_file(
    filepath: str,
    particle_features: Sequence[str],
    max_num_particles: int,
    eps: float = 1e-8,
    label_name: Optional[str] = None,
    entry_start: Optional[int] = None,
    entry_stop: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load one ROOT shard and construct the requested model feature tensor.

    Backwards-compatible wrapper around :func:`load_jetclass_arrays` used by
    the step-level LeJEPA pipeline. Returns ``(x_particles, y)``.
    """

    arrays = load_jetclass_arrays(
        filepath=filepath,
        particle_features=particle_features,
        max_num_particles=max_num_particles,
        eps=eps,
        label_name=label_name,
        entry_start=entry_start,
        entry_stop=entry_stop,
    )
    return arrays["x"], arrays["y"]


def collate_jetclass_tensors(
    batch: Sequence[Tuple[torch.Tensor, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """Stack fixed-size jets and derive padding from all-zero particle rows."""

    xs, ys = zip(*batch)
    x_particles = torch.stack(xs, dim=0)
    y = torch.stack(ys, dim=0)
    padding_mask = x_particles.eq(0).all(dim=-1)
    return {
        "x_particles": x_particles,
        "padding_mask": padding_mask,
        "y": y,
    }



# =====================================================================
# Controlled (manifest-based) access for cross-model benchmarking
# =====================================================================
#
# The step-level JetClassIterableDataset above streams *all* shards of the
# requested labels and is what the LeJEPA runs use. Benchmarks need the
# opposite: an explicit, reproducible list of events (identical for every
# model), exact signal-injection counts, and weak labels. Both paths share
# ``load_jetclass_arrays`` so the physics preprocessing is identical.

from dataclasses import dataclass, asdict
import math
from functools import lru_cache


@dataclass(frozen=True)
class JetClassSegment:
    """A contiguous event range [entry_start, entry_stop) of one ROOT shard.

    ``weak`` is the weak-supervision label attached to every event of the
    segment (e.g. 0 = reference, 1 = mixture, -1 = unused). ``source`` is a
    free-form tag ("background", "injected", "test", ...) used only for
    bookkeeping and diagnostics; models must never train on ``y``/``source``
    unless they are explicitly supervised baselines.
    """

    filepath: str
    label: str
    entry_start: int
    entry_stop: int
    weak: int = -1
    source: str = "background"

    @property
    def num_events(self) -> int:
        return int(self.entry_stop - self.entry_start)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, object]) -> "JetClassSegment":
        return JetClassSegment(**d)


@lru_cache(maxsize=4096)
def jetclass_num_entries(filepath: str) -> int:
    return int(uproot.open(filepath)["tree"].num_entries)


def label_files(split_dir: str, label: str) -> List[str]:
    prefix = LABEL_TO_FILE_PREFIX[label]
    files = sorted(glob(os.path.join(split_dir, f"{prefix}_*.root")))
    if not files:
        raise FileNotFoundError(f"No ROOT shards for {label!r} in {split_dir!r}.")
    return files


def make_label_segments(
    split_dir: str,
    label: str,
    num_events: int,
    *,
    file_fraction: Tuple[float, float] = (0.0, 1.0),
    seed: int = 0,
    random_offset: bool = False,
    weak: int = -1,
    source: str = "background",
) -> List[JetClassSegment]:
    """Deterministically pick ``num_events`` raw entries of one label.

    Files of the label are sorted, restricted to the fractional slice
    ``file_fraction`` of the sorted list (used to keep roles such as
    train / reference / injection on disjoint shards), shuffled with
    ``seed`` and consumed front to back. JetClass shards are internally
    shuffled, so a contiguous block is an i.i.d. sample. With
    ``random_offset`` each block starts at a seeded random entry (wrapping
    into a second segment), which decorrelates small injection samples
    drawn with different seeds.
    """

    if num_events < 0:
        raise ValueError("num_events must be non-negative.")
    if num_events == 0:
        return []
    files = label_files(split_dir, label)
    lo = int(math.floor(file_fraction[0] * len(files)))
    hi = int(math.floor(file_fraction[1] * len(files)))
    files = files[lo:hi]
    if not files:
        raise ValueError(f"file_fraction={file_fraction} selects no shard for {label}.")
    rng = random.Random(f"{seed}:{label}:{split_dir}:{file_fraction}")
    rng.shuffle(files)
    segments: List[JetClassSegment] = []
    remaining = int(num_events)
    for filepath in files:
        n = jetclass_num_entries(filepath)
        take = min(n, remaining)
        start = rng.randrange(n) if random_offset else 0
        first = min(take, n - start)
        segments.append(JetClassSegment(filepath, label, start, start + first, weak, source))
        if take > first:
            segments.append(JetClassSegment(filepath, label, 0, take - first, weak, source))
        remaining -= take
        if remaining == 0:
            break
    if remaining:
        raise ValueError(
            f"Requested {num_events} events of {label} but only "
            f"{num_events - remaining} exist in the selected shards."
        )
    return segments


def _split_into_chunks(segments: Sequence[JetClassSegment], chunk_size: int) -> List[JetClassSegment]:
    chunks: List[JetClassSegment] = []
    for seg in segments:
        start = seg.entry_start
        while start < seg.entry_stop:
            stop = min(seg.entry_stop, start + chunk_size)
            chunks.append(JetClassSegment(seg.filepath, seg.label, start, stop, seg.weak, seg.source))
            start = stop
    return chunks


class JetClassSegmentDataset(IterableDataset):
    """Stream an explicit list of JetClass event ranges.

    Each yielded item is a dict of tensors:
        ``x`` (N, F) particle features in the requested order,
        ``mask`` (N,) bool, True for valid particles,
        ``y`` (C,) one-hot truth label over ``JETCLASS_LABELS``,
        ``jet`` (J,) requested jet-level features (only if requested),
        ``weak`` scalar float weak label of the segment,
        ``injected`` scalar bool, True if the segment source is "injected".

    Modes
    -----
    * ``shuffle=False``: deterministic, every event exactly once in manifest
      order (per worker). Use for evaluation.
    * ``shuffle=True``: label-stratified streaming shuffle. Chunks (at most
      ``chunk_size`` events, each class-pure because JetClass shards are) are
      grouped by (label, weak label, source); every DataLoader worker owns
      chunks of EVERY group and keeps ``max(1, active_chunks // n_groups)``
      active chunks per group (``active_chunks`` if there is one group). Each
      event is drawn from a group with probability proportional to that
      group's remaining events in this worker (loaded + not yet loaded), then
      from one of its active chunks in proportion to what is left there. One
      pass still yields every event exactly once, and every batch (a batch
      comes from a single worker) carries the full class mix in the pool
      proportions instead of the few classes of a handful of chunks. Chunks
      with at most ``always_active_max`` events of an injected source are
      loaded up-front so they are spread uniformly over the pass.
    * ``infinite=True`` repeats passes with a new shuffle per pass.

    Work is split across DDP ranks and DataLoader workers at chunk level.
    """

    def __init__(
        self,
        segments: Sequence[JetClassSegment],
        particle_features: Sequence[str],
        max_num_particles: int = 128,
        jet_features: Sequence[str] = (),
        shuffle: bool = False,
        infinite: bool = False,
        seed: int = 0,
        chunk_size: int = 20000,
        active_chunks: int = 4,
        always_active_max: int = 20000,
        rank: int = 0,
        world_size: int = 1,
        dr_cut: bool = False,
    ):
        super().__init__()
        self.dr_cut = bool(dr_cut)
        if not segments:
            raise ValueError("JetClassSegmentDataset needs at least one segment.")
        self.segments = list(segments)
        for seg in self.segments:
            validate_requested_labels([seg.label])
        self.particle_features = list(particle_features)
        unknown = sorted(set(self.particle_features) - set(AVAILABLE_PARTICLE_FEATURES))
        if unknown:
            raise ValueError(f"Unsupported particle features: {unknown}")
        self.jet_features = list(jet_features)
        self.max_num_particles = int(max_num_particles)
        self.shuffle = bool(shuffle)
        self.infinite = bool(infinite)
        self.seed = int(seed)
        self.chunk_size = int(chunk_size)
        self.active_chunks = max(1, int(active_chunks))
        self.always_active_max = int(always_active_max)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.feature_names = list(self.particle_features)

    @property
    def num_events(self) -> int:
        return sum(seg.num_events for seg in self.segments)

    def _load_chunk(self, chunk: JetClassSegment) -> Dict[str, np.ndarray]:
        arrays = load_jetclass_arrays(
            chunk.filepath,
            self.particle_features,
            self.max_num_particles,
            label_name=chunk.label,
            jet_features=self.jet_features,
            entry_start=chunk.entry_start,
            entry_stop=chunk.entry_stop,
            dr_cut=self.dr_cut,
        )
        arrays["weak"] = np.full(len(arrays["x"]), float(chunk.weak), dtype=np.float32)
        arrays["injected"] = np.full(len(arrays["x"]), chunk.source == "injected", dtype=bool)
        return arrays

    @staticmethod
    def _event(arrays: Dict[str, np.ndarray], i: int) -> Dict[str, torch.Tensor]:
        item = {
            "x": torch.from_numpy(arrays["x"][i].copy()),
            "mask": torch.from_numpy(arrays["mask"][i].copy()),
            "y": torch.from_numpy(arrays["y"][i].copy()),
            "weak": torch.tensor(arrays["weak"][i]),
            "injected": torch.tensor(bool(arrays["injected"][i])),
        }
        if "jet" in arrays:
            item["jet"] = torch.from_numpy(arrays["jet"][i].copy())
        return item

    def _worker_chunks(self) -> List[JetClassSegment]:
        info = get_worker_info()
        wid = 0 if info is None else info.id
        nw = 1 if info is None else info.num_workers
        gid = self.rank * nw + wid
        gnum = self.world_size * nw
        # Adapt the chunk size so every worker receives several chunks.
        total = self.num_events
        size = max(1, min(self.chunk_size, math.ceil(total / max(1, 4 * gnum))))
        if not self.shuffle:
            chunks = _split_into_chunks(self.segments, size)
            return chunks[gid::gnum]
        # Shuffled streams: deal every group's chunks round-robin over the
        # workers, with the chunk size adapted per group so even a small group
        # reaches every worker; each worker then sees the full class mix.
        mine: List[JetClassSegment] = []
        for segs in self._groups(self.segments).values():
            n = sum(seg.num_events for seg in segs)
            g_size = max(1, min(size, math.ceil(n / max(1, gnum))))
            mine += _split_into_chunks(segs, g_size)[gid::gnum]
        return mine

    @staticmethod
    def _group_key(seg: JetClassSegment):
        return (seg.label, seg.weak, seg.source)

    @classmethod
    def _groups(cls, segments: Sequence[JetClassSegment]) -> Dict[tuple, List[JetClassSegment]]:
        groups: Dict[tuple, List[JetClassSegment]] = {}
        for seg in segments:
            groups.setdefault(cls._group_key(seg), []).append(seg)
        return groups

    def _stratified_pass(self, chunks: Sequence[JetClassSegment], rng: np.random.Generator):
        """One shuffled pass over this worker's chunks (see class docstring)."""
        groups = []
        by_key = self._groups([chunks[i] for i in rng.permutation(len(chunks))])
        per_group = self.active_chunks if len(by_key) == 1 else max(1, self.active_chunks // len(by_key))

        def activate(chunk):
            arrays = self._load_chunk(chunk)
            n = len(arrays["x"])
            if n == 0:
                return None
            return {"arrays": arrays, "perm": rng.permutation(n), "cursor": 0}

        for key in sorted(by_key, key=str):
            gchunks = by_key[key]
            small = all(c.num_events <= self.always_active_max and self._is_small_source(c)
                        for c in gchunks)
            g = {"queue": iter(gchunks), "active": [], "left": sum(c.num_events for c in gchunks),
                 "budget": len(gchunks) if small else per_group}
            groups.append(g)

        def refill(g):
            while len(g["active"]) < g["budget"]:
                chunk = next(g["queue"], None)
                if chunk is None:
                    return
                entry = activate(chunk)
                if entry is None:
                    g["left"] -= chunk.num_events
                    continue
                # empty-after-cuts or short chunks: trust the loaded count
                g["left"] += len(entry["perm"]) - chunk.num_events
                g["active"].append(entry)

        for g in groups:
            refill(g)
        groups = [g for g in groups if g["active"]]
        while groups:
            left = np.array([g["left"] for g in groups], dtype=np.float64)
            g = groups[int(rng.choice(len(groups), p=left / left.sum()))]
            act = g["active"]
            if len(act) == 1:
                k = 0
            else:
                rem = np.array([len(e["perm"]) - e["cursor"] for e in act], dtype=np.float64)
                k = int(rng.choice(len(act), p=rem / rem.sum()))
            entry = act[k]
            i = int(entry["perm"][entry["cursor"]])
            entry["cursor"] += 1
            g["left"] -= 1
            yield self._event(entry["arrays"], i)
            if entry["cursor"] >= len(entry["perm"]):
                act.pop(k)
                refill(g)
                if not act:
                    groups = [h for h in groups if h is not g]

    def __iter__(self):
        chunks = self._worker_chunks()
        info = get_worker_info()
        wid = 0 if info is None else info.id
        if not chunks and self.infinite:
            # Tiny pools (e.g. a handful of injected events) can have fewer
            # chunks than workers; an infinite stream then recycles the whole
            # pool in every worker instead of starving.
            chunks = _split_into_chunks(self.segments, max(1, self.chunk_size))
        pass_index = 0
        while True:
            if not chunks:
                return
            if not self.shuffle:
                for chunk in chunks:
                    arrays = self._load_chunk(chunk)
                    for i in range(len(arrays["x"])):
                        yield self._event(arrays, i)
            else:
                rng = np.random.default_rng(
                    [self.seed, self.rank, wid, pass_index]
                )
                yield from self._stratified_pass(chunks, rng)
            if not self.infinite:
                return
            pass_index += 1

    @staticmethod
    def _is_small_source(chunk: JetClassSegment) -> bool:
        return chunk.source == "injected"


def collate_benchmark(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """Stack benchmark items. ``padding_mask`` (True = padded) is provided for
    compatibility with the LeJEPA models; ``mask`` is True for valid nodes."""

    out = {key: torch.stack([item[key] for item in batch], dim=0) for key in batch[0]}
    out["padding_mask"] = ~out["mask"]
    out["x_particles"] = out["x"]
    return out


class ContaminatedIterableDataset(IterableDataset):
    """Inject events of ``inject`` into a step-level ``base`` stream.

    Every yielded event is, independently with probability ``fraction``, the
    next event of the (infinite) ``inject`` stream; otherwise the next event
    of ``base``. Items are emitted in the ``(x, y)`` tuple format of
    :class:`JetClassIterableDataset`, so the LeJEPA pipeline can consume a
    contaminated background stream without other changes. ``inject`` must
    be a :class:`JetClassSegmentDataset` with the same particle features.
    """

    def __init__(self, base: IterableDataset, inject: "JetClassSegmentDataset",
                 fraction: float, seed: int = 0):
        super().__init__()
        if not 0.0 <= fraction < 1.0:
            raise ValueError("fraction must be in [0, 1).")
        if list(inject.particle_features) != list(getattr(base, "feature_names", inject.particle_features)):
            raise ValueError("Injected and base streams must share the particle feature order.")
        self.base = base
        self.inject = inject
        self.fraction = float(fraction)
        self.seed = int(seed)
        self.feature_names = list(getattr(base, "feature_names", inject.particle_features))
        self.batch_normalized_feature_names = list(getattr(base, "batch_normalized_feature_names", []))
        self.filepaths = list(getattr(base, "filepaths", []))

    def __iter__(self):
        info = get_worker_info()
        wid = 0 if info is None else info.id
        rng = np.random.default_rng([self.seed, wid, getattr(self.base, "rank", 0)])
        inject_iter = iter(self.inject) if self.fraction > 0 else None
        for item in self.base:
            if inject_iter is not None and rng.random() < self.fraction:
                event = next(inject_iter)
                yield event["x"], event["y"]
            else:
                yield item



class SegmentTupleStream(IterableDataset):
    """Adapter: a manifest-based :class:`JetClassSegmentDataset` that yields
    ``(x, y)`` tuples and exposes the attributes of
    :class:`JetClassIterableDataset`, so step-level trainers (LeJEPA) can train
    on exactly the benchmark's event manifest."""

    def __init__(self, base: "JetClassSegmentDataset"):
        super().__init__()
        self.base = base
        self.feature_names = list(base.particle_features)
        self.particle_features = list(base.particle_features)
        self.batch_normalized_feature_names = [
            name for name in BATCH_NORMALIZED_FEATURES if name in self.feature_names
        ]
        self.max_num_particles = base.max_num_particles
        self.filepaths = sorted({seg.filepath for seg in base.segments})
        self.rank = getattr(base, "rank", 0)
        self.effective_active_shards = getattr(base, "active_chunks", None)

    @property
    def num_events(self) -> int:
        return self.base.num_events

    def __iter__(self):
        for item in self.base:
            yield item["x"], item["y"]


def load_segment_manifest(path: str, key: str = "train") -> List[JetClassSegment]:
    import json
    with open(path) as fh:
        payload = json.load(fh)
    return [JetClassSegment.from_dict(d) for d in payload[key]]


__all__ = [
    "SegmentTupleStream",
    "load_segment_manifest",
    "AVAILABLE_PARTICLE_FEATURES",
    "PARTICLE_FEATURES",
    "BATCH_NORMALIZED_FEATURES",
    "JETCLASS_LABELS",
    "JETCLASS_ROOT_LABELS",
    "FQCD_RECT_TOP_LEFT",
    "FQCD_RECT_ETA_LENGTH",
    "FQCD_RECT_PHI_LENGTH",
    "AVAILABLE_JET_FEATURES",
    "FEATURE_DEFINITIONS",
    "ContaminatedIterableDataset",
    "JetClassIterableDataset",
    "JetClassSegment",
    "JetClassSegmentDataset",
    "collate_benchmark",
    "collate_jetclass_tensors",
    "load_jetclass_arrays",
    "make_label_segments",
    "discover_jetclass_files",
    "load_and_preprocess_jetclass_file",
    "read_file",
    "validate_requested_labels",
]
