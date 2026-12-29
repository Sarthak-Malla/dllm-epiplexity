"""CPU preflight: python -m counterfactual.experiments.validation --check. GPU via validation.sbatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from ..tasks.validation import TASKS, SHARDS, SIZE, prepare, cohort
from ..decoding.validation import ARMS, generate
from ..decoding.canvas import EOS


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--folder",type=Path)
    parser.add_argument("--first",type=int,choices=SHARDS,default=0)
    args = parser.parse_args()
    from .models import tokenizer, load_models, probabilities
    from ..tasks.humaneval import passes
    import torch
    tok = tokenizer()
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader preflight failed")
    if args.check:
        for task in TASKS:
            docs, hashes, issues = set(),set(),[]
            for n,r in enumerate(cohort(task)):
                text,score,doc = prepare(task,n)
                if len(tok.encode(text))+SIZE>4096:
                    raise ValueError(doc)
                docs.add(doc)
                hashes.add(hashlib.sha256(text.encode()).hexdigest())
                answer = r["code"] if task=="mbpp" else r"\boxed{"+r["answer"]+"}"
                if not score(answer):
                    issues.append(doc)
            if len(docs)!=90 or len(hashes)!=90:
                raise ValueError("Duplicate input")
            print(task,len(docs),"unique prompts. Grading issues",issues,flush=True)
        return
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<1:
        raise RuntimeError("Use the Slurm launcher")
    torch.manual_seed(0)
    with torch.inference_mode():
        model = load_models("B")["B"]
        model.requires_grad_(False)
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected frozen B")
        for task in TASKS:
            with (args.folder/f"{task}.jsonl").open("x") as stream:
                for i in range(args.first,args.first+SHARDS[args.first]):
                    text,grade,doc = prepare(task,i)
                    ids = tok.encode(text)
                    if len(ids)+SIZE>4096:
                        raise ValueError(doc)
                    def predict(state,slots):
                        return probabilities(model,ids,state,slots,task)
                    arms = {}
                    for arm in ARMS:
                        start = time.monotonic()
                        result = generate(predict,SIZE,i,arm)
                        result["seconds"] = time.monotonic()-start
                        arms[arm] = result
                    scores = {}
                    for result in arms.values():
                        output = result["output"]
                        response = tok.decode(output[:output.index(EOS)] if EOS in output else output,
                                              skip_special_tokens=True)
                        if response not in scores:
                            scores[response]=int(grade(response))
                        result["grade"]=scores[response]
                    row = dict(task=task,index=i,doc=doc,arms=arms,
                               prompt_hash=hashlib.sha256(text.encode()).hexdigest())
                    print(json.dumps(row),file=stream,flush=True)
                    print(task,i,doc,{a:v["calls"] for a,v in arms.items()},flush=True)


if __name__=="__main__":
    main()
