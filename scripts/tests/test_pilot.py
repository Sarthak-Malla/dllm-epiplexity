"""Run PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s scripts/tests -p test_pilot.py."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "linear_probe"))
from data import prepare, REVISION, SIZES, verify
from types import SimpleNamespace
from unittest.mock import patch
from canvas import (PREFIXES, RESULT, SHAPES, PROTECTED, schedule, masked,
                    validate_reference, digest, select, load, state)
from extract import capture
from evaluate import evaluate, open_site, layer_pairs, read_layer

REPO = Path(__file__).resolve().parents[3] / "faithful-cot-multistep-arithmetic"


class Pilot(unittest.TestCase):
    def test_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                prepare(out, REPO, REVISION, sizes=dict.fromkeys(SIZES, 6))
            rows = [json.loads(line) for line in (out / "data.jsonl").read_text().splitlines()]
            self.assertEqual([r["split"] for r in rows], ["test"] * 6 + ["probing_train"] * 6)
            self.assertEqual(len({r["source"] for r in rows}), 12)
            self.assertTrue(all(r["question"].count("?") == 4 for r in rows))
            self.assertTrue(all(r["question"].endswith(r["source"]) for r in rows))
            for row in rows:
                tokens = [""] * 67
                for idx, name in ((25, "first"), (40, "first"), (45, "middle"),
                                  (60, "middle"), (65, "final")):
                    tokens[idx] = str(row[name])
                validate_reference(row, tokens)
                tokens[60] = "bad"
                with self.assertRaises(ValueError):
                    validate_reference(row, tokens)
            manifest = json.loads((out / "source.json").read_text())
            self.assertEqual(manifest["unique_sources"], 24)
            self.assertEqual([v["seed"] for v in manifest["splits"].values()], [42, 43, 44, 45])
            self.assertEqual(manifest["data_sha256"], hashlib.sha256((out / "data.jsonl").read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                verify(REPO, "bad revision")

    def test_prefixes(self):
        specs = schedule(PREFIXES, [], [], list(RESULT), "all")
        self.assertEqual([len(s["targets"]) for s in specs], [3, 3, 2, 2, 1, 1])
        for n, spec in zip(PREFIXES, specs):
            self.assertEqual(spec["sites"], list(range(n, 67)))
            self.assertEqual(spec["targets"], [t for t, p in RESULT.items() if p >= n])
            for target in spec["targets"]:
                self.assertFalse(PROTECTED[target].intersection(spec["visible"]))
        with self.assertRaises(ValueError):
            state([60], ["middle"], "targets", "leak")
        with self.assertRaises(ValueError):
            state([65], ["first"], "targets", "reverse")
        with self.assertRaises(ValueError):
            state([0], ["final"], "0", "unmasked")

    def test_random(self):
        args = ([], [17, 34, 50], [41, 42, 43], list(RESULT), "targets")
        specs = schedule(*args)
        self.assertEqual(specs, schedule(*args))
        self.assertEqual(len({tuple(s["visible"]) for s in specs}), 27)
        for i, spec in enumerate(specs):
            visible = spec["visible"]
            target, = spec["targets"]
            self.assertEqual(len(visible), [17, 34, 50][i % 3])
            if i % 3:
                self.assertLess(set(specs[i-1]["visible"]), set(visible))
            self.assertFalse(PROTECTED[target].intersection(visible))
            ids = np.arange(67)[None, :]
            a = masked(ids, spec, -1)
            b = masked(ids + 100, spec, -2)
            np.testing.assert_array_equal(a == -1, b == -2)
            np.testing.assert_array_equal(a[:, visible], ids[:, visible])
            self.assertTrue((a[:, list(PROTECTED[target])] == -1).all())

    def test_split_selection(self):
        rows = [dict(split=s) for s in ("test", "probing_train") for _ in range(SIZES[s])]
        ids = select(rows, [1000, 200], 42)
        self.assertEqual(ids, select(rows, [1000, 200], 42))
        self.assertEqual(len(set(ids)), 1200)
        self.assertEqual(sum(i < 2000 for i in ids), 200)
        self.assertEqual(len(layer_pairs("grid")), 896)
        self.assertEqual({d for d, _ in layer_pairs("scan")}, set(range(1, 29)))
        self.assertEqual({l for _, l in layer_pairs("scan")}, set(range(1, 33)))

    def test_readout_cpu(self):
        import torch

        # Exercise the real cache layout and classifier on narrow artificial layers.
        labels = np.arange(20) % 10
        rows = [dict(split=s, literals=[str(i)], first=0, middle=i) for s in ("test", "probing_train")
                for i in range(10)]
        spec = state(range(45), ["middle"], "45,46", "prefix-45")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(SHAPES, dream=(28, 10), llada=(32, 12)):
            folder = Path(tmp)
            data = "".join(json.dumps(row) + "\n" for row in rows).encode()
            (folder / "data.jsonl").write_bytes(data)
            meta = dict(revision=REVISION, data_sha256=digest(data))
            (folder / "source.json").write_text(json.dumps(meta))
            plan = dict(data_sha256=digest(data), selected=list(range(20)), states=[spec],
                        positions="45,46")
            (folder / "plan.json").write_text(json.dumps(plan))
            key = load(folder)[2]
            for family, (depth, width) in SHAPES.items():
                signal = torch.zeros(20, 69, width)
                signal[:, 47] = torch.eye(width)[labels] * 100
                signal[:, 48] = signal[:, 47]
                values = torch.arange(69).view(1, 69, 1).expand(20, -1, 10).float()
                fake = SimpleNamespace(hidden_states=[signal] * (depth + 1), logits=values)
                h, scores = capture(fake, family, 2, spec["sites"], list(range(10)))
                self.assertEqual(scores[0, 0, 0], 47 - int(family == "dream"))
                dest = folder / spec["name"] / family
                dest.mkdir(parents=True)
                np.save(dest / "states.npy", h.swapaxes(0, 1))
                np.save(dest / "digits.npy", scores.swapaxes(0, 1))
                info = dict(key=key, model=family, state=spec["name"])
                (dest / "complete.json").write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                open_site(folder, spec, 45, "stale", 20)
            arrays = open_site(folder, spec, 45, key, 20)
            self.assertEqual(read_layer(arrays, "dream", 28)[3, 3], 100)
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                evaluate(folder, folder / "out", REPO, REVISION, 42, 80, [(21, 24)], "cpu")
            results = [json.loads(line) for line in (folder / "out/scores.jsonl").read_text().splitlines()]
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertEqual(result["scores"]["joint"]["accuracy"], 1)
                self.assertEqual(result["scores"]["average"]["accuracy"], 1)
