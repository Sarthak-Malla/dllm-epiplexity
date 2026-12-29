"""User-run GPU entry via counterfactual/slurm/exposure.sbatch. CPU check via tasks.exposure."""
import argparse
import json
import os
from pathlib import Path
import time

import torch
from ..tasks.exposure import COHORT, TASKS, SIZES, SHARDS, KINDS, verify, prompt, grade, fingerprint
from ..decoding.canvas import EOS
from ..decoding.exposure import decode
from .models import tokenizer, load_models, probabilities


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first",type=int,choices=SHARDS)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<1:
        raise RuntimeError("Use the E11 Slurm launcher")
    from ..tasks.humaneval import passes
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader preflight failed")
    torch.manual_seed(0)
    data = json.loads(COHORT.read_text())
    tok = tokenizer()
    verify(data,tok)
    source = fingerprint()
    model = load_models("B")["B"].requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Expected frozen B")
    for task in TASKS:
        with (args.folder/f"{task}.jsonl").open("x") as stream:
            for i in range(args.first,args.first+SHARDS[args.first]):
                r = data[task][i]
                inputs = {k:tok.encode(prompt(r,k)) for k in ("base",*KINDS)}

                def predict(context,state,slots):
                    return probabilities(model,inputs[context],state,slots,task)

                start = time.monotonic()
                record = decode(predict,SIZES[task])
                record.update(index=i,task=task,doc=r["doc"],source=source,
                              seconds=time.monotonic()-start,lengths={k:len(v) for k,v in inputs.items()})
                grades = {}
                for a in record["arms"].values():
                    ids = a["output"]
                    response = tok.decode(ids[:ids.index(EOS)] if EOS in ids else ids,skip_special_tokens=True)
                    if response not in grades:
                        grades[response] = grade(r,response)
                    a["grade"] = grades[response]
                print(json.dumps(record,separators=(",",":")),file=stream,flush=True)
                print(task,i,r["doc"],record["forwards"],round(record["seconds"],2),flush=True)


if __name__=="__main__":
    main()
