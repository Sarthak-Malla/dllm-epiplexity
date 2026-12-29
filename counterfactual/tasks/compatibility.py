"""Build inputs once via python -m counterfactual.tasks.compatibility --build, omit flag to verify."""
import argparse
import ast
import hashlib
import json
import random
import re
from . import gsm8k, validation
from .exposure import MBPP, SIZES, TASKS, prompt, COHORT as E11
from .structure import COHORT as E12
from .humaneval import passes

COHORT = E11.with_name("e13-v1.json")
SHARDS = {0:4,4:23,27:23,50:23,73:23}
SEED = 1301


def assignment():
    rng = random.Random(SEED)
    return [b for _ in range(24) for b in rng.sample([3,5,7,9],4)]


def prior():
    from datasets import Dataset
    old = json.loads(E11.read_text())
    math = gsm8k.dataset()
    code = Dataset.from_file(str(MBPP))
    docs = {"gsm8k":set(range(1000))|{r["doc"] for r in old["gsm8k"]},
            "mbpp":{r["doc"] for r in old["mbpp"]+json.loads(E12.read_text())}}
    valid = validation.cohort("mbpp")
    docs["mbpp"].update(r["task_id"] for r in valid)
    questions = {"gsm8k":{math[i]["question"].strip() for i in docs["gsm8k"]},
                 "mbpp":{r["text"].strip() for r in list(code)+valid if r["task_id"] in docs["mbpp"]}}
    return {"gsm8k":math,"mbpp":code},docs,questions


def item(task,i,r):
    if task=="gsm8k":
        label = r["answer"].rsplit("#### ",1)[-1].strip().replace(",","")
        if re.fullmatch(r"-?\d+",label):
            return dict(task=task,doc=i,answer=label,
                        question=r["question"].strip()+"\nShow your reasoning. Put the final numeric answer in \\boxed{}.")
        return
    if r["test_setup_code"].strip() or len(r["test_list"])!=3:
        return
    try:
        tests = r["test_list"][1:]
        expressions = [ast.parse(t.strip()).body[0] for t in tests]
        if not all(isinstance(e,ast.Assert) and isinstance(e.test,ast.Compare) and
                   isinstance(e.test.left,ast.Call) and isinstance(e.test.left.func,ast.Name)
                   for e in expressions):
            return
        calls = [e.test.left for e in expressions]
        name = calls[0].func.id
        if calls[1].func.id!=name or ast.dump(calls[0])==ast.dump(calls[1]):
            return
        fn = next(f for f in ast.parse(r["code"]).body if isinstance(f,ast.FunctionDef) and f.name==name)
        signature = ast.unparse(fn.args)
    except (IndexError,StopIteration,SyntaxError):
        return
    return dict(task=task,doc=r["task_id"],test_list=tests,test_setup_code="",
                question=r["text"].strip()+f"\nDefine {name}({signature}). Return only Python code.")


def prepare(tok,existing=None):
    data,docs,questions = prior()
    result = {}
    for task,ds in data.items():
        order = list(range(len(ds)))
        random.Random(SEED).shuffle(order)
        selected = []
        for i in order:
            r = ds[i]
            doc = i if task=="gsm8k" else r["task_id"]
            text = r["question" if task=="gsm8k" else "text"].strip()
            if doc in docs[task] or text in questions[task]:
                continue
            row = item(task,i,r)
            if not row:
                continue
            ids = tok.encode(prompt(row,"base"))
            if len(ids)+SIZES[task]>4096 or 126336 in ids:
                continue
            if task=="mbpp" and not passes("\n".join([r["code"],*row["test_list"]])):
                continue
            row.update(block=assignment()[len(selected)],length=len(ids))
            selected.append(row)
            questions[task].add(text)
            if len(selected)==96:
                break
        if len(selected)!=96:
            raise ValueError(f"{task} only {len(selected)} eligible")
        result[task] = selected
    if existing is not None and result!=existing:
        raise ValueError("Frozen E13 cohort differs")
    return result


def fingerprint():
    return hashlib.sha256(COHORT.read_bytes()).hexdigest()


if __name__=="__main__":
    from ..experiments.models import tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    exists = COHORT.exists()
    data = prepare(tokenizer(),json.loads(COHORT.read_text()) if exists or not args.build else None)
    if not exists and args.build:
        with COHORT.open("x") as f:
            json.dump(data,f,sort_keys=True,indent=2)
            f.write("\n")
    print({t:len(d) for t,d in data.items()},fingerprint())
