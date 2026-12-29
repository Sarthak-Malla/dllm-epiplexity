"""Run python -m unittest discover -s scripts/tests -p test_validation.py from project root."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
KUDO = ROOT.parent / "faithful-cot-multistep-arithmetic"
sys.path.insert(0, str(ROOT / "scripts/linear_probe"))
sys.path.insert(0, str(KUDO / "src/scripts"))
from validation import choose, fit, metrics, transform
from torch_prover import TorchNoneLinearStochasticClassifier


class Validation(unittest.TestCase):
    def test_train_only(self):
        x = np.array([[0., 1], [2., 1], [100., 1]])
        z = transform(x, [0, 1], True)
        np.testing.assert_allclose(z, [[-1, 0], [1, 0], [99, 0]])

    def test_metrics(self):
        y = np.arange(20) % 10
        scores = metrics(np.eye(10)[y], y)
        self.assertEqual(scores["balanced"], 1)
        y = np.r_[y, np.zeros(10, dtype=int)]
        self.assertAlmostEqual(metrics(np.zeros((30, 10)), y)["balanced"], .1)

    def test_selection(self):
        rows = [dict(layer=l, epoch=e, dev_loss=(e-10)**2+l, normalized=n)
                for n in (True, False) for e in (10, 100) for l in (1, 28)]
        choices = choose(rows, "dream")
        self.assertEqual(choices["best_raw"], (1, False, 10))
        self.assertEqual(choices["final_standardized"], (28, True, 10))

    def test_upstream_parity(self):
        x = np.random.default_rng(1).normal(size=(40, 15)).astype(np.float32)
        y = np.arange(40) % 10
        train, held = np.arange(30), np.arange(30, 40)
        result = list(fit(x, y, train, held, False, [1, 3, 10], 42, .001, "cpu"))
        args = SimpleNamespace(n_layer=1, n_epoch=10, lr=.001, act_fn="relu",
                               label_map_path=KUDO / "experiments/preprocess/labels_0_9.json")
        torch.manual_seed(42)
        original = TorchNoneLinearStochasticClassifier(args, device=torch.device("cpu"))
        with contextlib.redirect_stderr(io.StringIO()):
            original.fit(torch.from_numpy(x[train]), y[train])
        expected = original.model(torch.from_numpy(x[held])).detach().numpy()
        np.testing.assert_allclose(result[-1][-1], expected)
