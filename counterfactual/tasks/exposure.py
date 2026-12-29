"""Prepare E11 once on CPU with python -m counterfactual.tasks.exposure --build."""
import argparse
import ast
from decimal import Decimal
import hashlib
import json
import operator
from pathlib import Path
import random
import re

from . import gsm8k, validation
from .humaneval import passes

ROOT = Path(__file__).resolve().parents[1]
COHORT = ROOT/"data/e11-v1.json"
TASKS = ("gsm8k","mbpp")
SIZES = dict(gsm8k=256,mbpp=512)
SHARDS = {0:4,4:12,16:12,28:12,40:12,52:12}
KINDS = ("correct","incorrect","unrelated")
SEED = 1101
MBPP = validation.FILES["mbpp"].with_name("mbpp-train.arrow")


def prompt(row,kind):
    hint = "" if kind=="base" else "\nAuxiliary note: "+row["hints"][kind]
    return ("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"+row["question"]+
            hint+"<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")


def grade(row,text):
    if row["task"]=="mbpp":
        return validation.code_grade(text,row)
    return validation.numeric(text,row["answer"])


def math_item(doc,r):
    work,answer = r["answer"].rsplit("#### ",1)
    answer = answer.strip().replace(",","")
    steps = re.findall(r"<<([^<>]+)>>",work)
    if not re.fullmatch(r"[1-9]\d+",answer) or len(steps)<3:
        return
    match = re.fullmatch(r"(\d+)\s*([+*/-])\s*(\d+)\s*=\s*(\d+)",steps[0])
    if not match:
        return
    x,op,y,v = match.groups()
    a,b,value = map(int,(x,y,v))
    fn = {"+":operator.add,"-":operator.sub,"*":operator.mul,"/":operator.truediv}[op]
    if not b or fn(Decimal(x),Decimal(y))!=value or value<2:
        return
    wrong = value+1 if value%10!=9 else value-1
    if int(answer) in (a,b,value,wrong):
        return
    question = r["question"]+"\nShow your reasoning. Put the final numeric answer in \\boxed{}."
    lhs = f"{x} {op} {y} = "
    return dict(task="gsm8k",doc=doc,question=question,answer=answer,
                hints=dict(correct=lhs+v,incorrect=lhs+str(wrong)))


def code_item(r):
    if len(r["test_list"])!=3 or r["test_setup_code"].strip():
        return
    try:
        tests = [ast.parse(t.strip()).body[0].test for t in r["test_list"]]
        first = tests[0]
        if not all(isinstance(e,ast.Compare) and len(e.ops)==1 and isinstance(e.ops[0],ast.Eq)
                   and isinstance(e.left,ast.Call) and isinstance(e.left.func,ast.Name)
                   and e.left.func.id==first.left.func.id for e in tests):
            return
        if len({ast.dump(e.left) for e in tests})!=3:
            return
        for e in tests:
            for a in e.left.args:
                ast.literal_eval(a)
        value = ast.literal_eval(first.comparators[0])
        if type(value) not in (int,bool):
            return
        if type(value)==bool:
            wrong = not value
        else:
            wrong = value-1 if value%10==9 else value+1
        name = first.left.func.id
        signature = next(s for s in ast.parse(r["code"]).body if isinstance(s,ast.FunctionDef) and s.name==name)
        args = ast.unparse(signature.args)
    except (SyntaxError,ValueError,AttributeError,IndexError,StopIteration,TypeError):
        return
    lhs = ast.unparse(first.left)+" == "
    if len(lhs)>120:
        return
    return dict(task="mbpp",doc=r["task_id"],question=r["text"]+f"\nDefine {name}({args}). Return only Python code.",
                hints=dict(correct=lhs+repr(value),incorrect=lhs+repr(wrong)),
                test_list=r["test_list"][1:],test_setup_code="")


def match(pool,tok):
    waiting,selected = {},[]
    for row in pool:
        lengths = [len(tok.encode(prompt(row,k))) for k in ("correct","incorrect")]
        if lengths[0]!=lengths[1]:
            continue
        peers = waiting.setdefault(lengths[0]-len(tok.encode(prompt(row,"base"))),[])
        for j,peer in enumerate(peers):
            for a,b in ((row,peer),(peer,row)):
                hint = b["hints"]["correct"]
                if a["task"]=="gsm8k":
                    if (int(a["answer"]) in map(int,re.findall(r"\d+",hint)) or
                            hint.split("=")[0]==a["hints"]["correct"].split("=")[0]):
                        break
                elif hint.split("(")[0]==a["hints"]["correct"].split("(")[0]:
                    break
                a["hints"]["unrelated"]=hint
                a["donor"]=b["doc"]
                if len(tok.encode(prompt(a,"unrelated")))!=len(tok.encode(prompt(a,"correct"))):
                    break
            else:
                selected.extend((row,peers.pop(j)))
                break
        else:
            peers.append(row)
        if len(selected)==64:
            random.Random(SEED).shuffle(selected)
            return selected
    raise ValueError(f"Only {len(selected)} matched prompts")


def build(tok):
    from datasets import Dataset
    gsm = gsm8k.dataset()
    code = Dataset.from_file(str(MBPP))
    def candidates(task):
        indices = list(range(1000,len(gsm))) if task=="gsm8k" else list(range(len(code)))
        random.Random(SEED).shuffle(indices)
        for i in indices:
            if task=="gsm8k":
                item = math_item(i,gsm[i])
            else:
                r = code[i]
                item = code_item(r)
                if item:
                    h = item["hints"]
                    checks = [r["code"],"assert "+h["correct"],"assert not ("+h["incorrect"]+")",
                              *item["test_list"]]
                    if not passes("\n".join(checks)):
                        continue
            if item:
                yield item
    return {t:match(candidates(t),tok) for t in TASKS}


def verify(data,tok):
    for task in TASKS:
        batch = data[task]
        lookup = {r["doc"]:r for r in batch}
        if len(batch)!=64 or len(lookup)!=64 or len({r["question"] for r in batch})!=64:
            raise ValueError("Invalid cohort")
        for r in batch:
            ids = {k:tok.encode(prompt(r,k)) for k in ("base",*KINDS)}
            hints = r["hints"]
            if (r["task"]!=task or len({len(ids[k]) for k in KINDS})!=1 or len(set(hints.values()))!=3
                    or lookup[r["donor"]]["donor"]!=r["doc"]
                    or hints["unrelated"]!=lookup[r["donor"]]["hints"]["correct"]
                    or max(map(len,ids.values()))+SIZES[task]>4096):
                raise ValueError(f"Bad controls {r['doc']}")
            if task=="gsm8k" and any(int(r["answer"]) in map(int,re.findall(r"\d+",s)) for s in hints.values()):
                raise ValueError("Answer literal in note")
        print(task,len(batch),"matched rows",flush=True)


def fingerprint():
    return hashlib.sha256(COHORT.read_bytes()).hexdigest()


if __name__=="__main__":
    from ..experiments.models import tokenizer
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    tok = tokenizer()
    data = build(tok) if args.build else json.loads(COHORT.read_text())
    verify(data,tok)
    if args.build:
        COHORT.parent.mkdir(exist_ok=True)
        encoded = json.dumps(data,sort_keys=True,indent=2)+"\n"
        if COHORT.exists() and COHORT.read_text()!=encoded:
            raise ValueError("Existing E11 cohort differs")
        if not COHORT.exists():
            with COHORT.open("x") as f:
                f.write(encoded)
    print(fingerprint())
