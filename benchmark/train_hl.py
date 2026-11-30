"""High-level-feature baselines.

* Unsupervised: kNN / Mahalanobis on standardised HL features of the
  (possibly contaminated) training pool (signal-fraction independent).
* Weakly supervised: IAD with a BDT ensemble (Finke et al., arXiv:2309.13111;
  paper settings N = 50, 50% validation split, <= 200 iterations), mixture =
  training pool + K signal, reference = reference pool, for every task
  signal x ``--cwola-fractions``.
HL features (``--hl-features``): "paper" = m_SD, tau21, tau32, tau43
(default); "extended" adds the constituent multiplicity, PID counts, leading
pT fraction, max |d0/sigma|, #(|d0/sigma| > 3).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from benchmark import common as C
from models.hl_features import (HL_FEATURE_NAMES, HL_JET_FEATURES, HL_PAPER_FEATURE_NAMES,
                                HL_PARTICLE_FEATURES, HGBEnsemble, hl_features)


def main():
    p = C.base_parser(__doc__)
    p.add_argument("--bdt-ensemble", type=int, default=50, help="Paper: N = 50.")
    p.add_argument("--hl-features", choices=["paper", "extended"], default="paper")
    p.add_argument("--signals", type=str, default="",
                   help="Comma list of signals for the BDT IAD (default: all task signals).")
    p.add_argument("--skip-unsupervised", action="store_true")
    args = p.parse_args()
    cfg, task, out = C.prepare_run(args, "hl")
    dev = C.get_device()
    load = lambda segs: C.collect(C.make_loader(segs, HL_PARTICLE_FEATURES, args.eval_batch_size,
                                                shuffle=False, num_workers=args.num_workers,
                                                jet_features=HL_JET_FEATURES),
                                  lambda b: {"f": hl_features(b, args.hl_features)}, dev)
    feat_names = HL_PAPER_FEATURE_NAMES if args.hl_features == "paper" else HL_FEATURE_NAMES
    test = load(C.test_segments(cfg))
    if not args.skip_unsupervised:
        bank = load(C.contaminated_pool(cfg, task, args, C.bank_events(args, cfg)))["f"]
        mu, sd = bank.mean(0), bank.std(0) + 1e-8
        z = lambda f: (f - mu) / sd
        scores = {f"hl_knn{k}": v for k, v in
                  C.knn_scores(z(bank), z(test["f"]), C.parse_ints(args.knn_ks), dev).items()}
        scores["hl_mahalanobis"] = C.mahalanobis_scores(z(bank), z(test["f"]))
        C.finalize(out, task, scores, test["label"], extra={"features": feat_names})

    fractions = C.parse_floats(args.cwola_fractions)
    if not fractions:
        return
    # Same 10M pool as every method: first half = mixture background,
    # second half = reference (default 5M + 5M; --cwola-n-mixture caps it).
    mix_bg, ref_bg = C.weak_halves(cfg, task, args.cwola_n_mixture)
    f_mix = load(mix_bg)["f"]
    f_ref = load(ref_bg)["f"]
    n_mix = len(f_mix)
    bkg = np.isin(test["label"], [C.CLASSES.index(c) for c in task.backgrounds])
    results = {}
    signals = [x if x.startswith("label_") else C.FROM_SHORT[x]
               for x in args.signals.split(",") if x] or list(task.signals)
    for signal in signals:
        k_max = max(C.num_injected(n_mix, f) for f in fractions)
        for seed in C.parse_ints(args.cwola_seeds):
            f_inj = load(C.injected_segments(cfg, signal, k_max, "inject", seed))["f"] if k_max else None
            for frac in fractions:
                k = C.num_injected(n_mix, frac)
                X = np.concatenate([f_ref, f_mix] + ([f_inj[:k]] if k else []))
                y = np.concatenate([np.zeros(len(f_ref)), np.ones(len(f_mix) + k)])
                s = HGBEnsemble(args.bdt_ensemble, seed=seed).fit(X, y).predict(test["f"])
                m = C.roc_metrics(s[bkg], s[test["label"] == C.CLASSES.index(signal)])
                results.setdefault(C.SHORT[signal], {}).setdefault(f"{frac:g}", []).append(
                    {"seed": seed, "num_injected": k, **m})
                print(f"[iad_bdt] {C.SHORT[signal]} eps={frac:g} K={k} AUC={m['auc']:.4f} "
                      f"SIC={m['sic_max']:.2f}", flush=True)
    C.write_json(out / "cwola_metrics.json", {"task": task.to_dict(), "n_mixture_background": n_mix,
                                              "classifier": f"HGB ensemble N={args.bdt_ensemble}",
                                              "features": feat_names, "results": results})


if __name__ == "__main__":
    main()
