# JetClass anomaly-detection benchmark

Cross-model benchmark used for the paper. Every method has its own training /
evaluation script in this folder (training loops live there), model code
lives in `models/`, and all methods read data through the shared
`datasets/jetclass_streaming.py` (`JetClassSegmentDataset`), so the physics
preprocessing and the events are identical across methods.

```
python benchmark/run_benchmark.py --tasks qcd --mode print     # list jobs
python benchmark/run_benchmark.py --tasks sm4 --mode local     # run inside a GPU allocation
python benchmark/run_benchmark.py --tasks qcd,sm4,loco --mode sbatch   # write sbatch scripts
python benchmark/run_benchmark.py --aggregate                  # CSV tables of all results
python benchmark/run_benchmark.py --tasks qcd --smoke --mode local --out runs/benchmark_smoke
```

`--mode sbatch` only writes scripts (`<out>/sbatch/*.sh` and `submit_all.sh`);
review them before submitting. Jobs whose result file exists are skipped.

## Tasks

| task | background (normal) | signals (anomalies) |
|---|---|---|
| `qcd` | QCD | the other 9 classes |
| `sm4` | QCD, Wqq, Zqq, Tbqq | Hbb, Hcc, Hgg, H4q, Hqql, Tbl |
| `loco_<X>` (10 tasks) | all classes except X | X |

## Event manifests (`benchmark/common.py`)

Disjoint shard roles, per class (train_100M: 100 shards x 100k events):

| role | shards | used for |
|---|---|---|
| `train` | train_100M 0-40% | unsupervised / SSL training, CWoLa mixture background, kNN bank |
| `reference` | train_100M 40-80% | CWoLa / IAD reference background |
| `inject` | train_100M 80-100% | signal injected into training sets / mixtures |
| `val`, `val_inject` | val_5M 0-60% / 60-100% | validation, weak validation |
| `test` | test_20M | fixed test set: 100k events per class, shared by all tasks and methods |

Backgrounds are split evenly over the task's background classes. A signal
fraction eps means exactly K = round(eps N / (1 - eps)) signal events among N
background events (eps = S / (S + B)), drawn from the `inject` role with
`--injection-seed`. Small injected samples are spread uniformly over the
epoch by the loader. The manifests of every run are saved in `manifest.json`.

## Metrics and outputs

Every run writes `test_metrics.json` (per score and per signal: AUC, max
SIC = eps_S / sqrt(eps_B) with eps_B >= 1e-4, 1/eps_B at eps_S = 0.3 and 0.5,
higher score = more anomalous). Weakly supervised runs write
`cwola_metrics.json`. Only model checkpoints are kept on disk; per-event
scores and representations are not cached (to save quota) and any other
metric is computed by re-running the saved model on the test set.

Representation methods share one evaluator (`common.evaluate_frozen_encoder`):
kNN (mean distance to the k nearest bank points, raw and L2-normalised,
k = 1, 5, 10, 30, 100) and Mahalanobis (raw, and L2-normalised with reg 1e-5
as in the jBOT notebook), with a bank of 1M events from the
method's own (possibly contaminated) training pool. Optional
`--cwola-fractions` adds a linear CWoLa probe on the frozen representation
(fp32 representations, ZCA-whitened with reference statistics; logistic regression
trained with ONE pass over the full 5M mixture + K signal vs 5M reference, i.e. the
IAD split, batch 4096, Adam 1e-3 cosine to 0, final weights). Every method
is evaluated on its pre-projector embedding (JetCLR / AnomalyCLR transformer
output, jBOT CLS token). LeJEPA is evaluated on both its representation-head
output (the SIGReg space; plain score names) and the pre-projector backbone
embedding (``cls_*`` scores, ``representation = cls`` rows in cwola_metrics.csv).

## Methods

| key | method | source code used | type |
|---|---|---|---|
| `supervised` | official pretrained ParT (10 classes, 100M jets), likelihood-ratio score | jet-universe/particle_transformer `models/ParT_full.pt`, weaver-core ParT (vendored, MIT) | supervised ceiling |
| `iad_part` | CWoLa / idealised AD with official ParT from scratch (`--iad-truth`: same events, true labels) | weaver-core ParT + Ranger (vendored, MIT) | weakly supervised |
| `hl` | kNN / Mahalanobis on high-level features | - | unsupervised |
| `hl_bdt` | IAD with a BDT ensemble on high-level features (Finke et al. 2023) | paper settings (N = 50, 50% val, <= 200 it), sk_cathode-style `HGBClassifier` | weakly supervised |
| `cnn_ae` | jet-image CNN autoencoder (Farina, Nakai, Shih 2018) | paper Appendix A.2 Keras code | unsupervised |
| `nae` | normalized autoencoder on jet images (Dillon et al. 2022) | heidelberg-hepml/normalized-autoencoders | unsupervised |
| `deep_svdd` | one-class Deep SVDD on jet images (Ruff et al. 2018) | lukasruff/Deep-SVDD-PyTorch | unsupervised (generic ML) |
| `jetclr` | JetCLR (Dillon et al. 2021) + kNN / Mahalanobis | bmdillon/JetCLR | self-supervised |
| `anomalyclr` | AnomalyCLR (Dillon et al. 2023), jet adaptation, + representation AE | bmdillon/AnomalyCLR | self-supervised |
| `jbot` | jBOT (Tsoi, Rankin 2026), PyTorch port | hftsoi/jbot (TensorFlow) | self-supervised |
| `lejepa` | ours: `scripts/run_train_lejepa_part.py` + shared evaluator | this repo | self-supervised |

Not included: OmniLearn/OmniLearned and Sophon (pre-trained with labels of all
JetClass classes, i.e. the anomalies are not unseen), CATHODE / ANODE /
CURTAINs / R-ANODE (resonant searches that need a sideband variable; on
single jets their idealised limit is the IAD baseline above), MPM (no
public code found).

### Hyper-parameters (paper / official-code defaults) and deviations

* **ParT** (supervised, IAD): official `JetClass_full.yaml` inputs and
  `example_ParticleTransformer.py` architecture, Ranger, batch 512,
  `flat+decay`; start LR 1e-3 (official) for true labels, 1e-4 for weak labels
  (at 1e-3 the weak-label fit stays at the prior, val loss = ln 2). Inputs are built exactly as weaver does (padding `wrap` for
  features/vectors, `constant` for the mask), verified identical to a direct
  re-derivation from the ROOT branches. IAD trains for `--iad-epochs` (default 20) over the weak dataset,
  scoring the final model (weaver: best validation accuracy; see "Model
  selection" below). Initialisation of the 2022 paper code (PyTorch defaults +
  nn.MultiheadAttention xavier in_proj), not weaver-core >= 0.5's moco /
  fix_init default.
* **JetCLR**: `extargs.py` defaults (50 constituents, model dim 1000, 4
  heads, 4 layers, 2 head layers, Adam 5e-5, batch 128, T = 0.1, 500 epochs on
  100k jets), same augmentation order, IR-safe continuous mask, pT / 600,
  representation h. Deviations: jets re-centred on the pT centroid (official
  data are pre-centred); no augmentation at test time; vectorised collinear
  splitting conserves pT exactly (see `models/jetclr_official.py`).
* **AnomalyCLR**: Table 1 (dims 160, Adam 5e-5, batch 128, 300 epochs,
  AnomCLR+), representation AE 256-128-64-32-16/5. The augmentations are
  defined for events in the paper and are adapted to constituents (see
  `models/anomalyclr_jets.py`): negatives use all three anomalous
  augmentations of the paper chosen uniformly (add-objects with eta-phi
  smear, constant-pT add-objects with the released multiplicity draw, pT
  shift; the released `neg_augs` default leaves the pT shift off), pT is
  divided by the mean background constituent pT (paper Sec. 4; estimated
  from the training pool), and the jet-object energy-smearing formula is
  applied to the summed neutral pT (per constituent it would smear by ~65%
  and drop ~7% of neutrals). CLR training-set size not stated -> 100k.
* **jBOT**: the notebook's anomaly-detection recipe (cell 36): jBOT-S
  (32/4/2, d_proj 16), 30 particles, 60 epochs with 10 warm-up epochs, batch
  1024, AdamW 2e-3, wd 1e-4, EMA 0.996, temps 0.04/0.1, KoLeo 0.01, Keras
  (glorot, zero-bias) initialisation; projection heads and losses in fp32.
  The paper v4 text quotes 100 epochs; the 5-class pre-training uses the base
  model (64/6/4/32, `--model-size base`) and 80 epochs. `--split-mode official` (default) reproduces the
  released augmentation, in which split daughters are truncated away and
  padded slots are smeared with sigma = 300; `paper` keeps the daughters.
* **NAE**: official architecture, sampler of the released pretrained jet
  model (z step 0.1, noise 0.05; x step 100, noise 1e-4 annealed, x in
  [0, 1]), paper learning rates (AE 1e-3, NAE 1e-5), batch 128 in both phases
  (paper AE batch 2048 gives only 4,185 AE steps in our budget, too few for the
  AE to leave its collapsed constant-output plateau; it escapes at ~4.7k steps),
  paper AE/NAE jet split 85.7% / 14.3%, no early stopping, Gaussian filter sigma 1. The NAE phase runs in fp32. Model selection without
  signal labels (smallest |<E+> - <E->|); the released trainer selects with
  signal AUCs.
* **CNN AE**: Keras architecture, Adam(1e-3, eps 1e-7), batch 1024, one full
  pass, scored with the final weights (the paper's Keras early stop,
  patience 3 on ~98-step epochs, fires on noise, so its point is only logged); jet images use the NAE pixelisation (40 x 40, 0.029 x
  0.035) instead of the 37 x 37 R = 1 images of the paper. For all image
  methods, pT outside the 40 x 40 grid (mean 0.4% QCD / 0.7% top) is dropped
  and the image renormalised.
* **Deep SVDD**: official CIFAR-10 schedule (AE 350 epochs, SVDD 150, lr 1e-4,
  batch 200, wd 5e-7), GCN-l1 + min-max preprocessing; LeNet adapted to
  1 x 40 x 40 (representation 200 = 8 x 5 x 5). SVDD phase, centre and
  scores in fp32.
* **HL BDT**: paper settings (Finke et al. Sec. II.B/III.A): ensemble of
  N = 50 HGB classifiers (lr 0.1, 31 leaves, class-balanced), each with a
  randomised 50% validation split, early stopping with patience 10, <= 200
  iterations; max_bins 127 as in the paper's code (its text says 255).
  Features: m_SD, tau21, tau32, tau43 (single-jet analogue of the paper's
  m_J + N-subjettiness sets); `--hl-features extended` adds multiplicity,
  PID counts, leading pT fraction and track displacement. The sk_cathode
  wrapper is re-implemented because it fits on the full X including its
  validation split (see `models/hl_features.py`).
* **LeJEPA**: backbone = official ParT size (128-d, 8 layers, 8 heads, pair
  MLP 64); objective / augmentation / optimiser settings of
  `train_jetclass_singlegpu-32.sh` (40 x 2000 steps, batch 128). It trains on
  the shared manifest (`benchmark/make_manifest.py` -> `--train-manifest`).

**Model selection.** Every method is scored with its FINAL model (IAD ParT,
CNN AE, JetCLR, LeJEPA backbone, AnomalyCLR, jBOT, Deep SVDD, and the linear
CWoLa probe, which trains a fixed number of full-batch steps). With a single
pass over unique jets there is no overfitting for early stopping to prevent,
and weak-label validation losses sit within ~1e-5 of ln 2, so best-validation
picks are noise (they selected epochs 1-3 of 20 in some IAD runs). Exceptions
follow the papers: NAE keeps its label-free |<E+> - <E->| rule (plus the
final-iterate score `energy_final`), and the HL BDT members early-stop on their
50% validation split as in Finke et al.

**Equal data, single pass.** Every method trains on the SAME 10M unique jets
(78,125 x 128) of the task's background classes, drawn from the whole JetClass
train split (QCD: all 10M QCD train jets; sm4: 2.5M per class; LOCO: 10M/9 per
class from random shards), and sees each training jet at most once. Each method
keeps its paper batch size (steps = 10M / batch, rounded down) and its LR
schedule shape, rescaled to the same fraction of training; multi-phase methods
(NAE, Deep SVDD) use disjoint consecutive parts of the pass. Image methods
build images on the fly. Training streams are shuffled label-stratified:
every DataLoader worker keeps one active chunk per (class, weak label, source)
group and draws each jet from a group in proportion to its remaining jets, so
every batch carries the full class mix (JetClass shards are class-pure; the
earlier 4-chunk pool gave sm4/LOCO batches only ~3 classes; those runs are in
runs/benchmark_archive/v2_unstratified_loader/). Weak supervision (IAD-ParT, HL BDT) splits the same
pool into a 5M mixture (+ K signal) and a 5M reference; the linear CWoLa probe
uses the same 5M + 5M halves; the kNN / Mahalanobis bank is the first 1M
jets of the pool. Injected signal comes from the signal class' own train
shards, which no task uses as background. Validation uses val_5M, testing a
fixed 100k jets per class of test_20M.
Training forward passes use bf16
autocast (contrastive / distillation losses, energies and Langevin chains in
fp32); EVERY test-time forward pass and score is fp32 (weak-label classifier
outputs can differ across jets by less than bf16 resolution). Finished runs are
re-evaluated in place from their final model with `--eval-only`
(`benchmark/make_reeval_jobs.py`, `benchmark/rescore_iad_part.py`).

## JetClass feature notes

* `part_deta` = sign(jet_eta) (eta - jet_eta) (parity flip for jet_eta < 0).
* One filtering rule for every method (= official ParT/weaver): jets with
  jet_pt > 0, jet_energy > 0, |jet_eta| <= 2.5 (never fires), constituents
  with pt > 0 and E > 0, the leading 128 constituents. There is NO Delta R cut
  (~0.5% of constituents lie outside Delta R = 0.8; `dr_cut=True` restores the
  legacy cut). All methods read the same event manifests. No pT-centroid re-centring is done in the
  loader (coordinates are relative to the jet axis); JetCLR, AnomalyCLR and the
  image methods re-centre on the pT centroid inside their own model code, as
  in their official pipelines; jBOT uses jet-axis coordinates like JetNet.
* `part_pt` in the legacy feature list is the pT FRACTION; use `part_pt_abs`
  for GeV. d0/dz errors are 0 for neutral particles.
* jet pT spectra of all classes agree (500-1000 GeV), but the WToQQ sample
  has a visibly different |jet_eta| distribution, so absolute eta must not
  be a model input.
