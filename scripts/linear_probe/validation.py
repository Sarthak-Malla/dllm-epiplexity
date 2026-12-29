"""Experiment 1. User launches scripts/linear_probe/slurms/validation.slurm.sh from the worktree."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from canvas import RESULT, SHAPES, load


def partitions(rows, seed, dev_size):
    from sklearn.model_selection import train_test_split
    y = np.array([row["middle"] for row in rows])
    pool = np.flatnonzero([row["split"] == "probing_train" for row in rows])
    test = np.flatnonzero([row["split"] == "test" for row in rows])
    train, dev = train_test_split(pool, test_size=dev_size, stratify=y[pool], random_state=seed)
    if len(pool) + len(test) != len(rows) or any(len(set(y[i])) != 10 for i in (train, dev, test)):
        raise ValueError("Expected disjoint pilot splits with ten classes each")
    return y, pool, train, dev, test


def metrics(logits, y):
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite probe output")
    pred = logits.argmax(1)
    shift = logits.astype(np.float64) - logits.max(1, keepdims=True)
    ce = np.log(np.exp(shift).sum(1)) - shift[np.arange(len(y)), y]
    recall = np.bincount(y[pred == y], minlength=10) / np.bincount(y, minlength=10)
    return dict(loss=float(ce.mean()), accuracy=float((pred == y).mean()),
                balanced=float(recall.mean()), mode_share=float(np.bincount(pred).max()/len(y)))


def transform(x, train, normalized):
    if not normalized:
        return x
    center = x[train].mean(0)
    scale = x[train].std(0)
    return (x - center) / np.where(scale > 1e-6, scale, 1.0)


def fit(x, y, train, held, normalized, epochs, seed, lr, device):
    """Kudo's one-layer full-batch SGD with intermediate measurements."""
    torch.manual_seed(seed)
    model = torch.nn.Linear(x.shape[1], 10).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    x = transform(x, train, normalized)
    a = torch.as_tensor(x[train], device=device)
    b = torch.as_tensor(x[held], device=device)
    labels = torch.as_tensor(y[train], device=device)
    last = 0
    for step in epochs:
        for _ in range(last, step):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(a), labels)
            loss.backward()
            optimizer.step()
        last = step
        with torch.no_grad():
            pred = model(b).cpu().numpy()
            yield step, metrics(model(a).cpu().numpy(), y[train]), metrics(pred, y[held]), pred


def curves(arrays, family, y, train, dev, epochs, seed, lr, device):
    from evaluate import read_layer
    for layer in range(1, SHAPES[family][0]+1):
        x = read_layer(arrays, family, layer)
        for norm in (False, True):
            for step, training, validation, _ in fit(x, y, train, dev, norm, epochs, seed, lr, device):
                row = dict(layer=layer, normalized=norm, epoch=step)
                row.update({"train_"+k: v for k, v in training.items()})
                row.update({"dev_"+k: v for k, v in validation.items()})
                yield row


def choose(history, family):
    depth = SHAPES[family][0]
    choices = {}
    for norm, tag in ((False, "raw"), (True, "standardized")):
        candidates = [r for r in history if r["normalized"] == norm]
        for scope, layers in (("best", range(1, depth+1)), ("final", [depth])):
            best = min((r for r in candidates if r["layer"] in layers),
                       key=lambda r: (r["dev_loss"], r["epoch"], r["layer"]))
            choices[f"{scope}_{tag}"] = (best["layer"], norm, best["epoch"])
    choices["pilot"] = (depth*3//4, False, 1000)
    return choices


def plot(history, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for norm, color, label in ((False, "tab:blue", "Raw"), (True, "tab:orange", "Standardized")):
        data = [r for r in history if r["normalized"] == norm]
        best = min(data, key=lambda r: r["dev_loss"])
        for ax, field, title in zip(axes[:2], ("dev_balanced", "dev_loss"),
                                    ("Balanced accuracy", "Cross-entropy")):
            trace = [r for r in data if r["epoch"] == best["epoch"]]
            ax.plot([r["layer"] for r in trace], [r[field] for r in trace],
                    color=color, label=f"{label}, epoch {best['epoch']}")
            ax.set(xlabel="Layer", title=f"Validation {title.lower()}")
            ax.legend(fontsize=8)
        trace = [r for r in data if r["layer"] == best["layer"]]
        for split, style in (("train", "--"), ("dev", "-")):
            axes[2].semilogx([r["epoch"] for r in trace], [r[split+"_loss"] for r in trace],
                             style, color=color, label=f"{label} L{best['layer']} {split}")
    axes[2].set(title="Convergence", xlabel="Epoch", ylabel="Cross-entropy")
    axes[2].legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cache, out, prefixes, seed, dev_size, lr, epochs, device="cuda"):
    from evaluate import open_site, read_layer
    plan, rows, key = load(cache)
    if len(set(plan["selected"])) != len(rows) or sorted(set(epochs)) != epochs or min(epochs) < 1:
        raise ValueError("Duplicate samples or invalid checkpoints")
    y, pool, train, dev, test = partitions(rows, seed, dev_size)
    specs = {s["name"]: s for s in plan["states"]}
    requested = [specs[f"prefix-{n}"] for n in prefixes]
    if any("middle" not in s["targets"] or RESULT["middle"] not in s["sites"] for s in requested):
        raise ValueError("Missing a masked middle-digit site")
    np.savez(out / "split.npz", train=train, dev=dev, test=test, selected=plan["selected"], y=y)
    print(f"Cache {key}, fit/dev/test {len(train)}/{len(dev)}/{len(test)}", flush=True)
    with (out / "summary.jsonl").open("x") as stream:
        for spec in requested:
            arrays = open_site(cache, spec, RESULT["middle"], key, len(rows))
            for family in SHAPES:
                name = f"{spec['name']}-{family}"
                print("Scanning", name, flush=True)
                history = []
                with (out / f"{name}.csv").open("x", newline="") as f:
                    for row in curves(arrays, family, y, train, dev, epochs, seed, lr, device):
                        if not history:
                            writer = csv.DictWriter(f, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        history.append(row)
                        if row["epoch"] == epochs[-1]:
                            f.flush()
                choices = choose(history, family)
                predictions = {"lm_head": arrays[family, "digits"][test]}
                for tag, (layer, norm, step) in choices.items():
                    x = read_layer(arrays, family, layer)
                    _, _, _, predictions[tag] = next(fit(x, y, pool, test, norm, [step], seed, lr, device))
                result = dict(state=spec["name"], model=family, cache_hash=key, choices=choices,
                              hidden_position=45, lm_head_position=44 if family=="dream" else 45,
                              test={k: metrics(v, y[test]) for k, v in predictions.items()})
                np.savez(out / f"{name}.npz", y=y[test], **predictions)
                print(json.dumps(result), file=stream, flush=True)
                print(json.dumps(result), flush=True)
                plot(history, out / f"{name}.png")


if __name__ == "__main__":
    cache, out, prefixes, seed, size, lr, epochs = sys.argv[1:]
    run(Path(cache), Path(out), list(map(int, prefixes.split(","))), int(seed), int(size),
        float(lr), list(map(int, epochs.split(","))))
