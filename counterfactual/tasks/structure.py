"""Prepare fresh MBPP tasks on CPU with python -m counterfactual.tasks.structure --build."""
import argparse
import ast
import hashlib
import json
import random
import re

from .exposure import COHORT as OLD, MBPP, code_item, prompt, passes

COHORT = OLD.with_name("e12-v1.json")
SHARDS = {0:4,4:20,24:20,44:20}
OPENINGS = {"free":"", "fixed":"```python\n"}
KINDS = ("base","call","correct","incorrect")
SIZE = 512


def inputs(row,opening,tok):
    return {k:tok.encode(prompt(row,k)+OPENINGS[opening]) for k in KINDS}


def grade(response,row):
    # Match validation.code_grade's extraction, including malformed openings.
    block = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)",response,re.S|re.I)
    code = block[1] if block else response
    try:
        ast.parse(code)
    except (SyntaxError,ValueError):
        return 0,0
    return 1,passes("\n".join(["",code,*row["test_list"]]))


def eligible(row,tok):
    for opening in OPENINGS:
        ids = inputs(row,opening,tok)
        if (len(ids["correct"])!=len(ids["incorrect"]) or
                max(map(len,ids.values()))+SIZE>4096):
            return False
    return True


def build(tok,exclude):
    from datasets import Dataset
    data = Dataset.from_file(str(MBPP))
    order = list(range(len(data)))
    random.Random(1201).shuffle(order)
    batch = []
    for i in order:
        source = data[i]
        if source["task_id"] in exclude:
            continue
        row = code_item(source)
        if not row:
            continue
        h = row["hints"]
        h["call"] = h["correct"].rsplit(" == ",1)[0]
        if eligible(row,tok) and passes("\n".join([source["code"],"assert "+h["correct"],
                                                   "assert not ("+h["incorrect"]+")",*row["test_list"]])):
            batch.append(row)
        if len(batch)==64:
            return batch
    raise ValueError(f"Only {len(batch)} eligible prompts")


def excluded():
    return {r["doc"] for r in json.loads(OLD.read_text())["mbpp"]}


def verify(batch,tok):
    docs = {r["doc"] for r in batch}
    if len(batch)!=64 or len(docs)!=64 or docs & excluded() or len({r["question"] for r in batch})!=64:
        raise ValueError("Invalid E12 coverage")
    for r in batch:
        h = r["hints"]
        if (not eligible(r,tok) or h["correct"]==h["incorrect"] or len(r["test_list"])!=2
                or any(h[k].rsplit(" == ",1)[0]!=h["call"] for k in ("correct","incorrect"))):
            raise ValueError(r["doc"])


def fingerprint():
    return hashlib.sha256(COHORT.read_bytes()+OLD.read_bytes()).hexdigest()


if __name__=="__main__":
    from ..experiments.models import tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    tok = tokenizer()
    batch = build(tok,excluded()) if args.build else json.loads(COHORT.read_text())
    verify(batch,tok)
    if args.build:
        encoded = json.dumps(batch,sort_keys=True,indent=2)+"\n"
        if not COHORT.exists():
            with COHORT.open("x") as f:
                f.write(encoded)
        elif COHORT.read_text()!=encoded:
            raise ValueError("Existing cohort differs")
    print(len(batch),fingerprint())
