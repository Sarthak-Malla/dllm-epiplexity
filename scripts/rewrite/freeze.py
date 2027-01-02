"""Freeze the unused question sets of stage 3 (CPU, downloads MATH and BBH once).

Run once from the worktree root:
    python scripts/rewrite/freeze.py
It writes scripts/rewrite/data/{gsm8k_fresh,mbpp_fresh,math_fresh,bbh}.jsonl and never
overwrites a file. gsm8k_fresh are the 800 training questions reserved earlier. mbpp_fresh
is MBPP's training and validation split. math_fresh are 500 MATH test problems outside
MATH500. bbh has 20 questions from each of the 27 tasks.
"""

import io
import json
import os
import random
import urllib.request
from pathlib import Path

os.environ.setdefault("HF_UPDATE_DOWNLOAD_COUNTS", "0")  # Its counting request hangs on the login node.
import datasets  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(__file__).resolve().parent / "data"
SEED, MATH_COUNT, BBH_COUNT = 20270102, 500, 20
ORDERS = ((0, 1, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
# Fixed revisions, fetched directly because the datasets client stalls on the login node.
MATH = "EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3"
BBH = "SaylorTwift/bbh/resolve/b5306be6f827cfafbb545ff5a51f96916029b0fd"
SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")


def test_split(repo: str, subset: str) -> list[dict]:
    url = f"https://huggingface.co/datasets/{repo}/{subset}/test-00000-of-00001.parquet"
    with urllib.request.urlopen(url, timeout=30) as reply:
        return pq.read_table(io.BytesIO(reply.read())).to_pylist()


def gsm8k_fresh() -> list[dict]:
    split = datasets.load_dataset("gsm8k", "main", split="train")
    return [split[i] for i in json.loads((ROOT / "scripts/referee/tasks/fresh_ids.json").read_text())]


def mbpp_fresh() -> list[dict]:
    parts = datasets.load_dataset("google-research-datasets/mbpp", "full")
    return [row for part in ("train", "validation") for row in parts[part]]


def math_fresh() -> list[dict]:
    used = {" ".join(row["problem"].split()) for row in datasets.load_dataset("HuggingFaceH4/MATH-500", split="test")}
    pool = [row for s in SUBJECTS for row in test_split(MATH, s)]
    left = [row for row in pool if " ".join(row["problem"].split()) not in used]
    print(f"MATH test: {len(pool)} problems, {len(pool) - len(left)} are in MATH500")
    return random.Random(SEED).sample(left, MATH_COUNT)


def bbh() -> list[dict]:
    import lm_eval

    rows = []
    for path in sorted((Path(lm_eval.__file__).parent / "tasks/bbh/cot_fewshot").glob("[a-z]*.yaml")):
        config = yaml.safe_load(path.read_text())
        shots = [f"Q: {s['input']}\nA: Let's think step by step.\n{s['target']}\n\n" for s in config["fewshot_config"]["samples"]]
        split = test_split(BBH, config["dataset_name"])
        for i in sorted(random.Random(f"{SEED}|{path.stem}").sample(range(len(split)), BBH_COUNT)):
            rows.append({"subset": path.stem, "index": i, "input": split[i]["input"], "target": split[i]["target"],
                         **{f"shots_{v}": config["description"] + "".join(shots[j] for j in order) for v, order in enumerate(ORDERS, 1)}})
    return rows


def main():
    DATA.mkdir(exist_ok=True)
    for make in (gsm8k_fresh, mbpp_fresh, math_fresh, bbh):
        out = DATA / f"{make.__name__}.jsonl"
        if out.exists():
            print(f"{out.name} already frozen")
            continue
        rows = make()
        out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{out.name}: {len(rows)} questions")


if __name__ == "__main__":
    main()
