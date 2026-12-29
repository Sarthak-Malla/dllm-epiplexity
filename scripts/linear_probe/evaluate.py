"""User-run readout stage: python evaluate.py CACHE OUTPUT (settings from the Slurm config)."""
import itertools
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.preprocessing import OneHotEncoder

from canvas import RESULT, SHAPES, load
from data import verify


def layer_pairs(value):
    if value == "grid":
        return list(itertools.product(range(1, 29), range(1, 33)))
    if value == "scan":
        return [(round(i * 28 / 32), i) for i in range(1, 33)]
    pairs = [tuple(map(int, pair.split(":"))) for pair in value.split(",")]
    if len(set(pairs)) != len(pairs) or any(not (1 <= a <= 28 and 1 <= b <= 32) for a, b in pairs):
        raise ValueError("Expected unique Dream:LLaDA layer pairs")
    return pairs


def open_site(folder, spec, site, key, size):
    arrays = {}
    index = spec["sites"].index(site)
    for family, dims in SHAPES.items():
        dest = folder / spec["name"] / family
        metadata = json.loads((dest / "complete.json").read_text())
        if metadata != dict(key=key, model=family, state=spec["name"]):
            raise ValueError("Unpaired feature cache")
        for file, shape, dtype in (("states", dims, np.uint16), ("digits", (10,), np.float32)):
            values = np.load(dest / f"{file}.npy", mmap_mode="r")
            if values.shape != (len(spec["sites"]), size, *shape) or values.dtype != dtype:
                raise ValueError("Invalid feature cache")
            arrays[family, file] = values[index]
    return arrays


def read_layer(arrays, family, depth):
    import torch

    bits = arrays[family, "states"][:, depth - 1].copy()
    return torch.from_numpy(bits).view(torch.bfloat16).float().numpy()


def arms(arrays, pair, train, test, seed):
    d, l = pair
    dream = read_layer(arrays, "dream", d)
    llada = read_layer(arrays, "llada", l)
    # A distinct second layer for each within-model control.
    d2 = 14 if d != 14 else 21
    l2 = 16 if l != 16 else 24
    yield "dream", f"d{d}", dream
    yield "llada", f"l{l}", llada
    yield "joint", None, np.hstack([dream, llada])
    yield "dream_pair", f"d{d2}+{d}", np.hstack([read_layer(arrays, "dream", d2), dream])
    other = read_layer(arrays, "llada", l2)
    yield "llada_pair", f"l{l2}+{l}", np.hstack([other, llada])
    rng = np.random.default_rng(seed)
    cols = rng.choice(llada.shape[1], dream.shape[1], replace=False)
    yield "llada_equal", f"eq{l2}+{l}", np.hstack([other[:, cols], llada[:, cols]])
    yield "joint_equal", None, np.hstack([dream, llada[:, cols]])
    shuffled = dream.copy()
    for subset in (train, test):
        shuffled[subset] = rng.permutation(shuffled[subset])
    yield "shuffled", None, np.hstack([shuffled, llada])


def probe(repo, features, labels, train, test, seed, epochs, device):
    import torch
    from torch_prover import TorchNoneLinearStochasticClassifier

    torch.manual_seed(seed)
    args = SimpleNamespace(n_layer=1, n_epoch=epochs, lr=0.001, act_fn="relu",
                           label_map_path=repo / "experiments/preprocess/labels_0_9.json")
    model = TorchNoneLinearStochasticClassifier(args, device=torch.device(device))
    tensor = torch.as_tensor(features[train], dtype=torch.float32, device=device)
    losses = model.fit(tensor, labels[train])["loss"]
    with torch.no_grad():
        # Upstream predict returns argmax only. Keep probabilities for ensembling.
        logits = model.model.eval()(torch.as_tensor(features[test], dtype=torch.float32))
        probs = logits.softmax(-1).numpy()
    if not np.isfinite(probs).all() or not np.isfinite(losses).all():
        raise ValueError("Non-finite probe fit")
    return probs


def compare(y, predictions):
    scores = {}
    predictions["average"] = (predictions["dream"] + predictions["llada"]) / 2
    joint = predictions["joint"].argmax(1) == y
    for arm, probs in predictions.items():
        correct = probs.argmax(1) == y
        loss = -np.log(np.clip(probs[np.arange(len(y)), y], 1e-30, 1)).mean()
        scores[arm] = dict(accuracy=float(correct.mean()), loss=float(loss),
                           joint_fixes=int((joint & ~correct).sum()),
                           joint_breaks=int((~joint & correct).sum()))
    return scores


def fit_site(repo, rows, arrays, spec, target, pairs, seed, epochs, device):
    train = np.array([r["split"] == "probing_train" for r in rows])
    test = ~train
    labels = np.array([r[target] for r in rows])
    # Add any already-visible upstream values to the literal-only control.
    shown = [t for t, pos in RESULT.items() if pos in spec["visible"]
             or {"first": 40, "middle": 60}.get(t) in spec["visible"]]
    literals = np.array([r["literals"] + [str(r[t]) for t in shown] for r in rows])
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(literals[train])
    cached = {}

    def fit(matrix):
        return probe(repo, matrix, labels, train, test, seed, epochs, device)

    controls = {"visible": fit(encoder.transform(literals)),
                "digit_logits": fit(np.hstack([arrays[m, "digits"] for m in SHAPES]))}
    for pair in pairs:
        predictions = controls.copy()
        for arm, key, matrix in arms(arrays, pair, train, test, seed):
            if key is None:
                predictions[arm] = fit(matrix)
            else:
                if key not in cached:
                    cached[key] = fit(matrix)
                predictions[arm] = cached[key]
        yield pair, compare(labels[test], predictions), predictions, labels[test]


def evaluate(folder, output, repo, revision, seed, epochs, pairs, device="cuda"):
    verify(repo, revision)
    sys.path.insert(0, str(repo / "src/scripts"))
    plan, rows, key = load(folder)
    if epochs <= 0 or not all(any(r["split"] == s for r in rows) for s in ("test", "probing_train")):
        raise ValueError("Invalid fit settings")
    if os.environ.get("STATE") and os.environ["STATE"] not in {s["name"] for s in plan["states"]}:
        raise ValueError("State absent from this cache")
    output.mkdir()
    with (output / "scores.jsonl").open("x") as stream:
        for spec in plan["states"]:
            if os.environ.get("STATE") and spec["name"] != os.environ["STATE"]:
                continue
            for site in spec["sites"]:
                arrays = open_site(folder, spec, site, key, len(rows))
                for target in spec["targets"]:
                    if plan["positions"] == "targets" and site != RESULT[target]:
                        continue
                    prefix = f"{spec['name']}-p{site}-{target}"
                    print(f"Probing {prefix}", flush=True)
                    results = fit_site(repo, rows, arrays, spec, target, pairs, seed, epochs, device)
                    for (d, l), scores, predictions, y in results:
                        record = dict(state=spec["name"], target=target, position=site, dream=d,
                                      llada=l, n_test=len(y), epochs=epochs, seed=seed, scores=scores)
                        # Save per-example outputs for prespecified comparisons, not the large grid.
                        if len(pairs) <= 32:
                            np.savez(output / f"{prefix}-d{d}-l{l}.npz", y=y, **predictions)
                        print(json.dumps(record), file=stream, flush=True)
                        print(prefix, d, l, "joint accuracy", scores["joint"]["accuracy"], flush=True)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]), Path(os.environ["KUDO"]),
             os.environ["KUDO_REV"], int(os.environ["SEED"]), int(os.environ["EPOCHS"]),
             layer_pairs(os.environ["PAIRS"]))
