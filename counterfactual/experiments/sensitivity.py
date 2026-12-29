"""CPU preflight via python -m counterfactual.experiments.sensitivity --check. GPU via sensitivity.sbatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from ..decoding.canvas import EOS
from ..decoding.sensitivity import GRID, sweep
from ..tasks.sensitivity import COUNTS, SHARDS, adapter, indices


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--folder",type=Path)
    parser.add_argument("--first",type=int,choices=SHARDS,default=0)
    args = parser.parse_args()
    import torch
    from .models import tokenizer,load_models,probabilities
    tok = tokenizer()
    if args.check:
        from ..analysis.landscape import load
        old = load("full",None)[0]
        for task,count in COUNTS.items():
            size,prepare = adapter(task)
            hashes,docs = set(),set()
            for i in range(count):
                text,_,doc = prepare(i)
                sha = hashlib.sha256(text.encode()).hexdigest()
                if task in old and (doc,sha)!=(old[task][i]["doc"],old[task][i]["prompt_hash"]):
                    raise ValueError("E09 mismatch")
                if len(tok.encode(text))+size>4096 or doc in docs or sha in hashes:
                    raise ValueError(doc)
                hashes.add(sha)
                docs.add(doc)
            print(task,count,"unique inputs verified")
        return
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<1:
        raise RuntimeError("Use the Slurm launcher")
    torch.manual_seed(0)
    with torch.inference_mode():
        model = load_models("B")["B"].requires_grad_(False)
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected frozen B")
        for task in COUNTS:
            size,prepare = adapter(task)
            with (args.folder/f"{task}.jsonl").open("x") as stream:
                for i in indices(args.first,task):
                    text,grade,doc = prepare(i)
                    ids = tok.encode(text)
                    if len(ids)+size>4096:
                        raise ValueError(doc)
                    def predict(state,slots):
                        return probabilities(model,ids,state,slots,task)
                    configs,scores = [],{}
                    for block,k in GRID:
                        start = time.monotonic()
                        result = sweep(predict,size,i,block,k)
                        result["seconds"] = time.monotonic()-start
                        for arm in result["arms"].values():
                            out = arm["output"]
                            response = tok.decode(out[:out.index(EOS)] if EOS in out else out,
                                                  skip_special_tokens=True)
                            if response not in scores:
                                scores[response] = int(grade(response))
                            arm["grade"] = scores[response]
                        configs.append(result)
                        print(task,i,doc,block,k,result["forwards"],round(result["seconds"],2),flush=True)
                    row = dict(task=task,index=i,doc=doc,prompt_hash=hashlib.sha256(text.encode()).hexdigest(),
                               configs=configs)
                    print(json.dumps(row,separators=(",",":")),file=stream,flush=True)


if __name__=="__main__":
    main()
