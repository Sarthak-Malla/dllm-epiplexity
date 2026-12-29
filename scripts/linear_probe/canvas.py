"""Prepare aligned inputs with python canvas.py DATA OUTPUT (settings from pilot.conf)."""
import hashlib
import json
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data import REVISION, SIZES

LENGTH = 67
RESULT = {"first": 25, "middle": 45, "final": 65}
# Mask every use of the target and of all computed values downstream.
PROTECTED = {"first": {25, 40, 45, 60, 65}, "middle": {45, 60, 65}, "final": {65}}
PREFIXES = (0, 25, 26, 45, 46, 65)
SHAPES = {"dream": (28, 3584), "llada": (32, 4096)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(folder):
    raw = (folder / "data.jsonl").read_bytes()
    source = json.loads((folder / "source.json").read_text())
    if source["revision"] != REVISION or source["data_sha256"] != digest(raw):
        raise ValueError("Wrong Kudo revision or dataset hash")
    rows = [json.loads(line) for line in raw.splitlines()]
    return rows, digest(raw)


def select(rows, sizes, seed):
    rng = random.Random(seed)
    chosen = []
    for split, n in zip(("probing_train", "test"), sizes, strict=True):
        ids = [i for i, row in enumerate(rows) if row["split"] == split]
        if len(ids) != SIZES[split] or not 0 < n <= len(ids):
            raise ValueError(f"Unexpected {split} size")
        chosen.extend(sorted(rng.sample(ids, n)))
    return chosen


def validate_reference(row, tokens):
    # Verify the exact arithmetic trace, including every result substitution.
    a, b, c = (eq.strip()[0] for eq in row["source"].split(";")[0].split(","))
    i, op1, j, op2, k, op3, d = row["literals"]
    x, y, z = (row[key] for key in RESULT)
    expected = (f" {a} = {i} {op1} {b} , {b} = {j} {op2} {c} , {c} = {k} {op3} {d}"
                f" , {c} = {x} , {b} = {j} {op2} {c} , {b} = {j} {op2} {x}"
                f" , {b} = {y} , {a} = {i} {op1} {b} , {a} = {i} {op1} {y} , {a} = {z}\n")
    if row["reference"] != expected or len(tokens) != LENGTH:
        raise ValueError(f"Unexpected reference layout at {row['split']}:{row['index']}")
    for pos, label in ((25, x), (40, x), (45, y), (60, y), (65, z)):
        if tokens[pos] != str(label):
            raise ValueError(f"Bad answer span at token {pos}")


def align(rows, tokenizers):
    encoded = {name: [] for name in SHAPES}
    for row in rows:
        reference = row["reference"]
        pieces = []
        for name in SHAPES:
            tok = tokenizers[name]
            ids = tok.encode(reference, add_special_tokens=False)
            if tok.decode(ids, clean_up_tokenization_spaces=False) != reference:
                raise ValueError("Reference failed tokenization round trip")
            pieces.append(tok.convert_ids_to_tokens(ids))
            encoded[name].append(ids)
        if pieces[0] != pieces[1]:
            raise ValueError(f"Different response token boundaries at {row['split']}:{row['index']}")
        validate_reference(row, pieces[0])
    return {name: np.asarray(ids, dtype=np.int32) for name, ids in encoded.items()}


def state(visible, targets, positions, name):
    visible = sorted(visible)
    hidden = set(range(LENGTH)) - set(visible)
    if not set(visible) <= set(range(LENGTH)) or len(visible) != len(set(visible)):
        raise ValueError("Invalid visible indices")
    if not targets or any(not PROTECTED[t] <= hidden for t in targets):
        raise ValueError("Target or dependent result is visible")
    if positions == "all":
        sites = sorted(hidden)
    elif positions == "targets":
        sites = [RESULT[t] for t in targets]
    else:
        sites = sorted(set(map(int, positions.split(","))))
    if not set(sites) <= hidden:
        raise ValueError("Cannot probe revealed or out-of-range positions")
    return dict(name=name, visible=visible, targets=targets, sites=sites)


def schedule(prefixes, counts, seeds, targets, positions):
    if not targets or not set(targets) <= RESULT.keys():
        raise ValueError("Unknown target")
    states = []
    for n in prefixes:
        if n not in PREFIXES:
            raise ValueError("Invalid prefix checkpoint")
        allowed = [t for t in targets if RESULT[t] >= n]
        if allowed:
            states.append(state(range(n), allowed, positions, f"prefix-{n}"))
    for target in targets:
        for seed in seeds:
            # One permutation per target and seed, independent of values and shared
            # by all examples. The visible sets are nested as the count grows.
            order = sorted(set(range(LENGTH)) - PROTECTED[target])
            random.Random(seed).shuffle(order)
            for n in counts:
                if not 0 < n <= len(order):
                    raise ValueError("Random visibility count would expose a protected result")
                states.append(state(order[:n], [target], positions, f"random-{target}-{seed}-{n}"))
    if not states or len({s["name"] for s in states}) != len(states):
        raise ValueError("Empty or duplicate schedule")
    return states


def masked(ids, spec, mask_id):
    result = np.full_like(ids, mask_id)
    result[:, spec["visible"]] = ids[:, spec["visible"]]
    return result


def integers(key):
    return [int(v) for v in os.environ[key].split(",") if v]


def prepare(data, out):
    import dllm

    rows, key = read_rows(data)
    env = os.environ
    selected = select(rows, integers("SAMPLES"), int(env["SEED"]))
    positions = env["POSITIONS"]
    states = schedule(integers("PREFIXES"), integers("RANDOM_COUNTS"), integers("MASK_SEEDS"),
                      env["TARGETS"].split(","), "targets")
    if env.get("STATE"):
        states = [s for s in states if s["name"] == env["STATE"]]
        if not states:
            raise ValueError("Unknown state or target")
    if positions != "targets":
        states = [state(s["visible"], s["targets"], positions, s["name"]) for s in states]
    models = {name: env[name.upper()] for name in SHAPES}
    toks = {name: dllm.utils.get_tokenizer(model_args=SimpleNamespace(model_name_or_path=path))
            for name, path in models.items()}
    encoded = align(rows, toks)
    plan = dict(positions=positions, data_sha256=key, checked=len(rows), selected=selected, models=models, states=states)
    for name, ids in encoded.items():
        np.save(out / f"{name}_tokens.npy", ids[selected])
    slots = sum(len(s["sites"]) for s in states)
    size = slots * len(selected) * sum(d*w*2 + 40 for d, w in SHAPES.values())
    print(f"Aligned {len(rows)} references. Selected {len(selected)} rows, "
          f"{len(states)} states, {slots} sites. Cache estimate {size / 1e9:.2f} GB.")
    if size > shutil.disk_usage(out).free:
        raise OSError("Insufficient space for selected positions")
    plan["bytes"] = size
    plan["token_hashes"] = {name: digest(ids[selected].tobytes()) for name, ids in encoded.items()}
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")


def load(folder):
    raw = (folder / "plan.json").read_bytes()
    plan = json.loads(raw)
    rows, key = read_rows(folder)
    if plan["data_sha256"] != key:
        raise ValueError("Data changed after alignment")
    for spec in plan["states"]:
        state(spec["visible"], spec["targets"], ",".join(map(str, spec["sites"])), spec["name"])
    return plan, [rows[i] for i in plan["selected"]], digest(raw)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
