"""Run python -m unittest discover -s scripts/tests -p test_complementarity.py from the worktree."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linear_probe"))
from complementarity import batched_fit, paired, preprocess, select, refit, check_split
from validation import fit


class Grid(unittest.TestCase):
    def test_same_sgd(self):
        x = np.random.default_rng(8).normal(size=(3, 40, 15)).astype("f")
        y = np.arange(40) % 10
        _, z = list(batched_fit(torch.from_numpy(x), y[:30], [1, 10], 42, .001))[-1]
        for a, b in zip(x, z):
            ref = next(fit(a, y, np.arange(30), np.arange(30,40), False, [10], 42, .001, "cpu"))
            np.testing.assert_allclose(ref[-1], b, atol=1e-6)

    def test_grid(self):
        rng = np.random.default_rng(2)
        y = np.arange(60) % 10
        train, dev, test = np.arange(30), np.arange(30, 40), np.arange(40,60)
        raw = {k: rng.normal(size=(60, width)).astype("f") for k,width in
               (("D1", 5), ("D2", 5), ("L1", 8), ("L2", 8), ("L3", 8))}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            x = preprocess(raw, train, True, 42)
            options = (train, dev, [1, 4], 42, .001, "cpu", 2, out)
            chosen = select(x, y, *options, "toy")
            self.assertEqual(len((out/"toy.csv").read_text().splitlines()), 7)
            p = refit(x, chosen, y, np.r_[train,dev], test, 42, .001, "cpu")
            self.assertEqual(p["joint"].shape, (20, 10))
            altered = y.copy()
            altered[test] = 0
            for arr in raw.values():
                arr[test] += 123
            self.assertEqual(chosen, select(preprocess(raw, train, True, 42), altered, *options, "repeat"))

    def test_stats(self):
        good = np.eye(10)
        result = paired(good, np.roll(good, 1, axis=1), np.arange(10), 42, 100)
        self.assertEqual(result["fixes"], 10)
        self.assertEqual(result["breaks"], 0)
        self.assertEqual(result["mcnemar"], 2/1024)
        self.assertEqual(result["ci95"], [1, 1])

    def test_split(self):
        plan = dict(selected=list(range(1200)))
        rows = [dict(middle=i%10, split="test" if i>=1000 else "probing_train") for i in range(1200)]
        s = dict(selected=plan["selected"], y=np.arange(1200)%10, train=np.arange(800),
                 dev=np.arange(800,1000), test=np.arange(1000,1200))
        check_split(s, plan, rows)
        s["dev"][0] = 1
        with self.assertRaises(ValueError):
            check_split(s, plan, rows)
