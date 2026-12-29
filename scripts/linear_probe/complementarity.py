"""Experiment 2. User submits scripts/linear_probe/slurms/complementarity.slurm.sh."""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from canvas import SHAPES, load
from validation import metrics, transform


def check_split(split, plan, rows):
    if not np.array_equal(split["selected"], plan["selected"]) or len(set(plan["selected"])) != len(rows):
        raise ValueError("Cache selection changed")
    labels = np.asarray([r["middle"] for r in rows])
    if not np.array_equal(split["y"], labels):
        raise ValueError("Label mismatch")
    train, dev, test = (split[k] for k in ("train", "dev", "test"))
    pool = np.flatnonzero([r["split"] == "probing_train" for r in rows])
    if (not np.array_equal(np.sort(np.r_[train, dev]), pool)
            or not np.array_equal(test, np.flatnonzero([r["split"] == "test" for r in rows]))
            or [len(train), len(dev), len(test)] != [800, 200, 200]):
        raise ValueError("Invalid Experiment 1 split")
    return labels, pool, train, dev, test


def probabilities(z):
    v = np.exp(z.astype(np.float64) - z.max(axis=1, keepdims=True))
    return v / v.sum(axis=1, keepdims=True)


def average(a, b):
    # Return log probabilities so metrics() also accepts the averaged predictions.
    return np.log(np.maximum((probabilities(a) + probabilities(b)) / 2, 1e-300))


@torch.no_grad()
def batched_fit(x, labels, epochs, seed, lr):
    """Independent full-batch SGD on each [rows, features] slice. Held rows come last."""
    count, _, width = x.shape
    n = len(labels)
    torch.manual_seed(seed)
    initial = torch.nn.Linear(width, 10)
    w = initial.weight.T.contiguous().to(x.device).repeat(count, 1, 1)
    b = initial.bias.to(x.device).repeat(count, 1, 1)
    train = x[:, :n]
    target = torch.nn.functional.one_hot(torch.as_tensor(labels, device=x.device), 10).float()
    last = 0
    for step in epochs:
        for _ in range(last, step):
            residual = (torch.bmm(train, w) + b).softmax(-1).sub_(target)
            w.add_(torch.bmm(train.transpose(1, 2), residual), alpha=-lr/n)
            b.add_(residual.sum(1, keepdim=True), alpha=-lr/n)
        last = step
        yield step, (torch.bmm(x[:, n:], w) + b).cpu().numpy()


def search(matrices, names, y, train, dev, epochs, seed, lr, device, batch):
    """No test features enter optimization, normalization or model selection."""
    order = np.r_[train, dev]
    for start in range(0, len(names), batch):
        keys = names[start:start+batch]
        x = torch.as_tensor(np.stack([matrices(k)[order] for k in keys]), device=device)
        winners = {}
        for step, logits in batched_fit(x, y[train], epochs, seed, lr):
            for key, z in zip(keys, logits):
                if not np.isfinite(z).all():
                    raise ValueError(f"Nonfinite validation logits at {key}, step {step}")
                stats = metrics(z, y[dev])
                if key not in winners or stats["loss"] < winners[key][0]["loss"]:
                    winners[key] = (dict(epoch=step, **stats), z.copy())
        yield from winners.items()


def paired(joint, base, labels, seed, samples):
    diff = (joint.argmax(1) == labels).astype(int) - (base.argmax(1) == labels)
    wins, losses = int(sum(diff > 0)), int(sum(diff < 0))
    n = wins + losses
    p = 2 * sum(math.comb(n, i) for i in range(min(wins, losses)+1)) / (2**n)
    draws = np.random.default_rng(seed).choice(diff, size=(samples, len(diff))).mean(1)
    return dict(fixes=wins, breaks=losses, delta=float(diff.mean()),
                ci95=np.quantile(draws, [.025, .975]).tolist(), mcnemar=min(p, 1.0))


def matrix(x, key):
    return np.concatenate([x[k] for k in key], axis=1) if len(key)>1 else x[key[0]]


def select(x, y, train, dev, epochs, seed, lr, device, batch, out, tag):
    def scan(keys):
        return search(lambda k: matrix(x, k), keys, y, train, dev, epochs, seed, lr, device, batch)

    dreams = [k for k in x if k.startswith("D")]
    lladas = [k for k in x if k.startswith("L") and not k.endswith("s")]
    singles = {key[0]: result for group in (dreams, lladas)
               for key, result in scan([(k,) for k in group])}
    rank = lambda k: singles[k][0]["loss"]
    d1, d2 = sorted(dreams, key=rank)[:2]
    l1, l2 = sorted(lladas, key=rank)[:2]
    best = min(singles, key=rank)
    chosen = {name: dict(keys=[key], **singles[key][0]) for name, key in
              (("dream", d1), ("llada", l1), ("standalone", best))}
    (out / f"{tag}_singles.json").write_text(json.dumps({k:v[0] for k,v in singles.items()}, indent=2))
    records = []
    grid = [(a,b) for a in dreams for b in lladas]
    with (out / f"{tag}.csv").open("x", newline="") as f:
        for (a,b), (stats, _) in scan(grid):
            sa, sb = singles[a], singles[b]
            avg = metrics(average(sa[1], sb[1]), y[dev])
            row = dict(dream=int(a[1:]), llada=int(b[1:]), **stats,
                       average_accuracy=avg["accuracy"], average_loss=avg["loss"],
                       local_gain=stats["accuracy"] - max(sa[0]["accuracy"], sb[0]["accuracy"]),
                       global_gain=stats["accuracy"] - singles[best][0]["accuracy"])
            if not records:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            records.append(row)
            for name, candidate in (("joint", stats), ("average", avg)):
                if name not in chosen or candidate["loss"] < chosen[name]["loss"]:
                    chosen[name] = dict(keys=[a,b], **candidate)
            if len(records) % 32 == 0:
                print(tag, len(records), "/", len(grid), flush=True)
                f.flush()
    # Both two-layer controls and the matched joint have exactly 2 * Dream width.
    a, b = chosen["joint"]["keys"]
    chosen["average"]["epochs"] = [singles[k][0]["epoch"] for k in chosen["average"]["keys"]]
    chosen["same_pair_average"] = dict(keys=[a,b], epochs=[singles[k][0]["epoch"] for k in (a,b)])
    controls = [(d1,d2), (l1,l2), (l1+"s",l2+"s"), (a,b+"s")]
    for keys, (stats, _) in (next(scan([pair])) for pair in controls):
        name = {(d1,d2):"dream_pair", (l1,l2):"llada_pair", (l1+"s",l2+"s"):"llada_equal",
                (a,b+"s"):"joint_equal"}[keys]
        chosen[name] = dict(keys=keys, **stats)
    return chosen


def preprocess(raw, train, norm, seed):
    x = {k: transform(v, train, norm) for k,v in raw.items()}
    cols = np.random.default_rng(seed).choice(x["L1"].shape[1], x["D1"].shape[1], replace=False)
    for key in raw:
        if key.startswith("L"):
            x[key+"s"] = x[key][:, cols]
    return x


def refit(x, choices, y, pool, test, seed, lr, device):
    cache = {}

    def predict(keys, epoch):
        key = tuple(keys), epoch
        if key not in cache:
            values = matrix(x, keys)[np.r_[pool, test]]
            tensor = torch.as_tensor(values[None], device=device)
            _, prediction = next(batched_fit(tensor, y[pool], [epoch], seed, lr))
            cache[key] = prediction[0]
        return cache[key]

    predictions = {}
    for name, spec in choices.items():
        if "epochs" in spec:
            predictions[name] = average(*(predict([k], e) for k,e in zip(spec["keys"], spec["epochs"])))
        else:
            predictions[name] = predict(spec["keys"], spec["epoch"])
    return predictions


def run(cache, validation, out, seed, lr, epochs, batch, samples, device="cuda"):
    from evaluate import open_site, read_layer
    plan, rows, key = load(cache)
    if not all(json.loads(line)["cache_hash"] == key for line in (validation/"summary.jsonl").read_text().splitlines()):
        raise ValueError("Experiment 1 used a different cache")
    with np.load(validation/"split.npz") as split:
        y, pool, train, dev, test = check_split(split, plan, rows)
    spec = next(s for s in plan["states"] if s["name"] == "prefix-0")
    if spec["visible"] or "middle" not in spec["targets"]:
        raise ValueError("Expected fully masked middle target")
    arrays = open_site(cache, spec, 45, key, len(rows))
    raw = {model[0].upper()+str(i): read_layer(arrays, model, i)
           for model,(depth, _) in SHAPES.items() for i in range(1, depth+1)}
    modes = {"raw": False, "standardized": True}
    choices = {}
    for tag, norm in modes.items():
        x = preprocess(raw, train, norm, seed)
        choices[tag] = select(x, y, train, dev, epochs, seed, lr, device, batch, out, tag)
        del x
    # Lock both choices before any evaluation on pilot test labels.
    winners = {arm: min(modes, key=lambda t: choices[t][arm]["loss"])
               for arm in ("joint", "standalone", "average", "dream_pair", "llada_pair")}
    lock = dict(cache_hash=key, choices=choices, winners=winners)
    (out/"selection.json").write_text(json.dumps(lock, indent=2))
    print("Selected on validation", winners, flush=True)
    preds = {}
    for tag, norm in modes.items():
        x = preprocess(raw, pool, norm, seed)
        fits = refit(x, choices[tag], y, pool, test, seed, lr, device)
        preds.update({tag+"_"+k: v for k,v in fits.items()})
        del x
    labels = y[test]
    scores = {k: metrics(v, labels) for k,v in preds.items()}
    primary = winners["joint"]+"_joint"
    comparisons = {name: paired(preds[primary], preds[name], labels, seed, samples)
                   for name in preds if name != primary}
    matched = {tag: {base: paired(preds[tag+"_joint_equal"], preds[tag+"_"+base], labels, seed, samples)
                     for base in ("dream_pair", "llada_equal")} for tag in modes}
    baseline = winners["standalone"]+"_standalone"
    summary = dict(primary=primary, baseline=baseline, scores=scores, comparisons=comparisons, matched=matched)
    np.savez(out/"predictions.npz", y=labels, indices=np.array(plan["selected"])[test], **preds)
    (out/"summary.json").write_text(json.dumps(summary, indent=2))
    print(primary, scores[primary], baseline, scores[baseline], comparisons[baseline])


if __name__ == "__main__":
    cache, validation, out, seed, lr, steps, batch, samples = sys.argv[1:]
    run(Path(cache), Path(validation), Path(out), int(seed), float(lr),
        list(map(int, steps.split(","))), int(batch), int(samples))
