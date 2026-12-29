"""User launch via counterfactual/slurm/structure.sbatch. CPU check via tasks.structure."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from ..tasks.structure import COHORT, SHARDS, OPENINGS, inputs, verify, fingerprint, passes
from ..decoding.structure import run, arithmetic
from ..tasks.exposure import COHORT as OLD, prompt
from .models import tokenizer, load_models, probabilities


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first",type=int,choices=SHARDS)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<1:
        raise RuntimeError("Use the E12 Slurm launcher")
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader preflight failed")
    torch.manual_seed(0)
    data = json.loads(COHORT.read_text())
    math = json.loads(OLD.read_text())["gsm8k"]
    tok = tokenizer()
    verify(data,tok)
    source = fingerprint()
    model = load_models("B")["B"].requires_grad_(False)
    if model.training:
        raise RuntimeError("Expected frozen B")
    with (args.folder/"gsm8k.jsonl").open("x") as stream:
        for i in range(args.first,args.first+SHARDS[args.first]):
            row = math[i]
            ids = {k:tok.encode(prompt(row,k)) for k in ("base","correct","incorrect")}

            def predict_math(context,state,slots):
                return probabilities(model,ids[context],state,slots,"gsm8k")

            start = time.monotonic()
            record = arithmetic(predict_math,row,tok)
            record.update(seconds=time.monotonic()-start,lengths={k:len(v) for k,v in ids.items()},
                          index=i,doc=row["doc"],source=source)
            print(i,row["doc"],"math",record["forwards"],round(record["seconds"],2),flush=True)
            print(json.dumps(record,separators=(",",":")),file=stream,flush=True)
    with (args.folder/"mbpp.jsonl").open("x") as stream:
        for i in range(args.first,args.first+SHARDS[args.first]):
            row = data[i]
            record = dict(index=i,doc=row["doc"],source=source)
            for opening in OPENINGS:
                ids = inputs(row,opening,tok)

                def predict(context,state,slots):
                    return probabilities(model,ids[context],state,slots,"mbpp")

                start = time.monotonic()
                result = run(predict,opening,row,tok)
                result.update(seconds=time.monotonic()-start,lengths={k:len(v) for k,v in ids.items()})
                record[opening] = result
                print(i,row["doc"],opening,result["forwards"],round(result["seconds"],2),flush=True)
            print(json.dumps(record,separators=(",",":")),file=stream,flush=True)


if __name__=="__main__":
    main()
