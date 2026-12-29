"""Freeze CPU inputs once using python -m counterfactual.tasks.feedback --build. Omit --build to verify."""
import argparse
import ast
from functools import lru_cache
import hashlib
import json
import random
import re

from . import compatibility, ifeval, validation
from .exposure import prompt
from .humaneval import passes

SEED = 1501
COHORT = compatibility.COHORT.with_name("e15-v1.json")
SIZES = {"gsm8k":256, "mbpp":512, "ifeval":512}
SHARDS = {0:4, 4:31, 35:31, 66:31, 97:31}
SPLITS = {"fit":192, "gate":72, "holdout":48}


def fingerprint():
    return hashlib.sha256(COHORT.read_bytes()).hexdigest()


def wrapped(row, b, d):
    b_ids = b.encode(prompt(row,"base"))
    d_ids = d.apply_chat_template([dict(role="user",content=row["question"])],
                                  tokenize=True,add_generation_prompt=True)
    return b_ids, d_ids


@lru_cache(maxsize=1)
def instruction_checker():
    from langdetect import DetectorFactory
    from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
    DetectorFactory.seed = 0
    return InputExample, test_instruction_following_strict


def grade(row,text):
    if row["task"]=="ifeval":
        example, check = instruction_checker()
        return int(check(example(**row["spec"]),text).follow_all_instructions)
    if row["task"]=="mbpp":
        return validation.code_grade(text,row)
    return validation.numeric(text,row["answer"])


def synthetic(split):
    """Training-only independent problem instances. No benchmark data or external teachers."""
    rng = random.Random(SEED+list(SPLITS).index(split))
    rows = []
    for i in range(SPLITS[split]):
        # Disjoint numeric ranges and names separate instances across splits.
        n = 100*(1+list(SPLITS).index(split))+i//3
        k = rng.randint(2,9)
        v = rng.randint(12,97)
        if i%3==0:
            q = f"A store packs {k} crates of {n} screws and discards {v} screws. How many remain? Explain and box the answer."
            target = str(k*n-v)
            text = (f"First calculate the number of screws in the crates. There are {k} times {n} = {k*n} screws. "
                    f"Discarding {v} leaves {k*n} - {v} = {target} screws. The answer is \\boxed{{{target}}}.")
            row = dict(task="gsm8k",answer=target)
        elif i%3==1:
            name = f"adjust_{n}"
            q = f"Write Python code for {name}(xs). Return a list with each input multiplied by {k} then increased by {v}."
            text = (f"\x60\x60\x60python\ndef {name}(xs):\n    result = []\n    for value in xs:\n"
                    f"        result.append(value * {k} + {v})\n    return result\n\x60\x60\x60")
            row = dict(task="mbpp",test_setup_code="",test_list=[
                f"assert {name}({xs}) == {[x*k+v for x in xs]}" for xs in ([],[-1,3],[0,2,8])])
        else:
            q = f"Print exactly {k+3} lines numbered from 1. Each line must have the form 'Entry {n} item NUMBER'."
            text = "\n".join(f"Entry {n} item {j+1}" for j in range(k+3))
            row = dict(task="exact")
        rows.append(dict(row,question=q,reference=text,doc=f"synthetic-{split}-{i}"))
    return rows


def synthetic_grade(row,text):
    if not row["doc"].startswith("synthetic-"):
        raise ValueError("Calibration requires a generated example")
    return int(text.strip()==row["reference"]) if row["task"]=="exact" else grade(row,text)


def normalized(text):
    return " ".join(text.casefold().split())


def select():
    data, ids, questions = compatibility.prior()
    old = json.loads(compatibility.COHORT.read_text())
    result = {}
    for task,ds in data.items():
        ids[task].update(r["doc"] for r in old[task])
        source = list(range(len(ds)))
        random.Random(SEED).shuffle(source)
        chosen, seen = [], {normalized(s) for s in questions[task]}
        key = "text" if task=="mbpp" else "question"
        seen.update(normalized(r[key]) for i,r in enumerate(ds)
                    if (r["task_id"] if task=="mbpp" else i) in ids[task])
        for i in source:
            r = ds[i]
            text = normalized(r[key])
            if text in seen:
                continue
            if task=="gsm8k":
                item = compatibility.item(task,i,r)
                if not item:
                    continue
            else:
                if r["test_setup_code"].strip() or len(r["test_list"])!=3:
                    continue
                try:
                    signature = next(f for f in ast.parse(r["code"]).body if isinstance(f,ast.FunctionDef)
                                     and re.search(r"\b"+re.escape(f.name)+r"\s*\(",r["test_list"][0]))
                except (SyntaxError, StopIteration):
                    continue
                if not passes("\n".join([r["code"],*r["test_list"]])):
                    continue
                q = r["text"].strip()+f"\nDefine {signature.name}({ast.unparse(signature.args)}). Return only Python code."
                item = dict(task=task,doc=r["task_id"],question=q,test_list=r["test_list"],test_setup_code="")
            seen.add(text)
            chosen.append(item)
            if len(chosen)==128:
                break
        if len(chosen)!=128:
            raise ValueError(f"Only {len(chosen)} fresh {task} prompts")
        result[task] = chosen
    rows = ifeval.ifeval_rows()
    prior = random.Random(42).sample(range(len(rows)),64)
    seen = {normalized(rows[i]["prompt"]) for i in prior}
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    result["ifeval"] = []
    for i in order:
        spec = rows[i]
        key = normalized(spec["prompt"])
        if key not in seen:
            result["ifeval"].append(dict(task="ifeval",doc=spec["key"],question=spec["prompt"].strip(),spec=spec))
            seen.add(key)
        if len(result["ifeval"])==128:
            break
    return result


def verify(data,b,d):
    from ..decoding.feedback import prompt_weights
    if set(data)!=set(SIZES):
        raise ValueError("Task coverage")
    seen = set()
    for task,group in data.items():
        if len(group)!=128 or len({r["doc"] for r in group})!=128:
            raise ValueError("Incomplete cohort")
        for r in group:
            if r["task"]!=task or normalized(r["question"]) in seen:
                raise ValueError("Task identity or duplicate")
            seen.add(normalized(r["question"]))
            for tok,ids in zip((b,d),wrapped(r,b,d)):
                if tok.mask_token_id in ids or len(ids)+5*SIZES[task]//4>4096:
                    raise ValueError("Invalid prompt")
                prompt_weights(tok,ids,r["question"],d.byte_decoder)
            if task=="ifeval":
                grade(r,"Test.")
        print(task,len(group),flush=True)
    for split in SPLITS:
        for r in synthetic(split):
            key = normalized(r["question"])
            if key in seen or not synthetic_grade(r,r["reference"]):
                raise ValueError("Synthetic data conflict")
            seen.add(key)
            if len(b.encode(r["reference"],add_special_tokens=False))<=16:
                raise ValueError("No synthetic targets after first block")


if __name__=="__main__":
    from ..experiments.dream import assets, tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    data = select() if args.build else json.loads(COHORT.read_text())
    verify(data,tokenizer(),assets())
    if args.build:
        with COHORT.open("x") as out:
            json.dump(data,out,ensure_ascii=False)
    print(fingerprint())
