"""Synthetic-ROOT checks of the manifest-based benchmark data path."""
import tempfile
import unittest
from pathlib import Path

import awkward as ak
import numpy as np
import torch
import uproot

from datasets import jetclass_streaming as jc


def _write_shard(path, label, n, offset):
    m = 5
    rng = np.random.default_rng(offset)
    branches = {name: ak.Array(rng.uniform(0.5, 2.0, (n, m)).tolist()) for name in jc.RAW_PARTICLE_FEATURES}
    branches["part_deta"] = ak.Array(rng.uniform(-0.3, 0.3, (n, m)).tolist())
    branches["part_dphi"] = ak.Array(rng.uniform(-0.3, 0.3, (n, m)).tolist())
    # encode the global event id in px of the first particle
    px = rng.uniform(0.5, 2.0, (n, m))
    px[:, 0] = offset + np.arange(n)
    branches["part_px"] = ak.Array(px.tolist())
    jets = {"jet_pt": 500.0, "jet_eta": 0.1, "jet_phi": 0.0, "jet_energy": 600.0, "jet_nparticles": m,
            "jet_sdmass": 80.0, "jet_tau1": 0.4, "jet_tau2": 0.2, "jet_tau3": 0.1, "jet_tau4": 0.05}
    branches.update({k: np.full(n, v, dtype=np.float32) for k, v in jets.items()})
    branches.update({name: np.full(n, int(name == label), dtype=np.int32) for name in jc.JETCLASS_ROOT_LABELS})
    with uproot.recreate(path) as f:
        f["tree"] = branches


class BenchmarkDataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for label, prefix in (("label_QCD", "ZJetsToNuNu"), ("label_Hbb", "HToBB")):
            for i in range(5):
                _write_shard(self.root / f"{prefix}_{i:03d}.root", label, 200,
                             offset=(0 if label == "label_QCD" else 10_000) + 1000 * i)

    def ids(self, items):
        return [int(it["x"][0, 0].item()) for it in items]

    def test_exact_counts_disjoint_roles_and_uniform_injection(self):
        bkg = jc.make_label_segments(str(self.root), "label_QCD", 450, file_fraction=(0.0, 0.6), seed=1)
        ref = jc.make_label_segments(str(self.root), "label_QCD", 300, file_fraction=(0.6, 1.0), seed=1)
        inj = jc.make_label_segments(str(self.root), "label_Hbb", 7, file_fraction=(0.8, 1.0), seed=3,
                                     random_offset=True, source="injected")
        self.assertEqual(sum(s.num_events for s in bkg), 450)
        self.assertEqual(sum(s.num_events for s in inj), 7)
        self.assertFalse({s.filepath for s in bkg} & {s.filepath for s in ref})
        for workers in (0, 2):
            ds = jc.JetClassSegmentDataset(bkg + inj, ["part_px", "part_ptrel", "part_mask"], 8,
                                           jet_features=["jet_tau21"], shuffle=True, seed=0)
            loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=workers)
            items = list(loader)
            ids = self.ids(items)
            self.assertEqual(len(ids), 457)
            self.assertEqual(len(set(ids)), 457)                  # each event exactly once
            pos = [i for i, it in enumerate(items) if bool(it["injected"])]
            self.assertEqual(len(pos), 7)
            self.assertGreater(max(pos) - min(pos), 100)          # spread, not a burst
            self.assertAlmostEqual(float(items[0]["jet"][0]), 0.5, places=5)

    def test_shuffled_batches_mix_all_labels(self):
        qcd = jc.make_label_segments(str(self.root), "label_QCD", 1000, seed=1)
        hbb = jc.make_label_segments(str(self.root), "label_Hbb", 1000, seed=1)
        for workers in (0, 2):
            ds = jc.JetClassSegmentDataset(qcd + hbb, ["part_px"], 8, shuffle=True, seed=0,
                                           chunk_size=100, active_chunks=1)
            loader = torch.utils.data.DataLoader(ds, batch_size=50, num_workers=workers)
            ids, fracs = [], []
            for b in loader:
                ids += b["x"][:, 0, 0].long().tolist()
                fracs.append(float(b["y"].argmax(-1).eq(jc.JETCLASS_LABELS.index("label_Hbb")).float().mean()))
            self.assertEqual(len(ids), 2000)
            self.assertEqual(len(set(ids)), 2000)                # each event exactly once
            # every batch carries both classes near the 50/50 pool ratio
            self.assertGreater(min(fracs[:-1]), 0.2)
            self.assertLess(max(fracs[:-1]), 0.8)

    def test_deterministic_eval_and_halving(self):
        segs = jc.make_label_segments(str(self.root), "label_QCD", 300, seed=2)
        a = self.ids(jc.JetClassSegmentDataset(segs, ["part_px"], 8))
        b = self.ids(jc.JetClassSegmentDataset(segs, ["part_px"], 8))
        self.assertEqual(a, b)
        from benchmark.common import halve_by_label
        first, second = halve_by_label(segs)
        self.assertEqual(sum(s.num_events for s in first), 150)
        self.assertEqual(sum(s.num_events for s in second), 150)

    def test_legacy_features_unchanged(self):
        f = str(self.root / "ZJetsToNuNu_000.root")
        x_old, y_old = jc.load_and_preprocess_jetclass_file(f, jc.PARTICLE_FEATURES, 8, label_name="label_QCD")
        arr = jc.load_jetclass_arrays(f, jc.PARTICLE_FEATURES + ["part_ptrel"], 8, label_name="label_QCD")
        np.testing.assert_array_equal(arr["x"][..., :len(jc.PARTICLE_FEATURES)], x_old)
        np.testing.assert_array_equal(arr["x"][..., -1], x_old[..., jc.PARTICLE_FEATURES.index("part_pt")])


if __name__ == "__main__":
    unittest.main()
