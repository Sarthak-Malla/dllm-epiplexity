"""User launcher counterfactual/slurm/compatibility.sbatch. Check inputs via tasks.compatibility."""
import argparse
import json
import os
from pathlib import Path
import time
import torch

from ..decoding.canvas import EOS
from ..decoding.compatibility import run
from ..tasks.compatibility import COHORT, TASKS, SHARDS, SIZES, fingerprint, prompt, passes
from ..tasks.exposure import grade
from .models import load_models, tokenizer, probabilities


def grades(outputs,tok,row):
    cache,result = {},{}
    for key,ids in outputs.items():
        text = tok.decode(ids[:ids.index(EOS)] if EOS in ids else ids,skip_special_tokens=True)
        if text not in cache:
            cache[text] = grade(row,text)
        result[key] = cache[text]
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first",type=int,choices=SHARDS)
    parser.add_argument("folder",type=Path)
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<2:
        raise RuntimeError("Use the E13 two-GPU Slurm launcher")
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader preflight failed")
    torch.manual_seed(0)
    data = json.loads(COHORT.read_text())
    sha = fingerprint()
    tok = tokenizer()
    models = load_models()
    hardware = {}
    for key,model in models.items():
        model.requires_grad_(False)
        if model.training:
            raise RuntimeError("Expected frozen models")
        hardware[key] = dict(device=str(model.device),name=torch.cuda.get_device_name(model.device),
                             resident_bytes=torch.cuda.memory_allocated(model.device))
    if models["A"].device==models["B"].device:
        raise RuntimeError("Expected distinct GPUs")
    print(hardware,flush=True)
    for task in TASKS:
        with (args.folder/f"{task}.jsonl").open("x") as stream:
            for i in range(args.first,args.first+SHARDS[args.first]):
                row = data[task][i]
                ids = tok.encode(prompt(row,"base"))
                if len(ids)!=row["length"]:
                    raise ValueError("Tokenizer drift")
                timers = {k:[] for k in models}

                def predict(key,state,slots):
                    model = models[key]
                    with torch.cuda.device(model.device):
                        begin,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                        begin.record()
                        p = probabilities(model,ids,state,slots,task)
                        end.record()
                        timers[key].append((begin,end))
                        return p

                start = time.perf_counter()
                record = run(predict,SIZES[task],row["block"])
                for model in models.values():
                    torch.cuda.synchronize(model.device)
                elapsed = time.perf_counter()-start
                device_seconds = {k:sum(a.elapsed_time(b) for a,b in pairs)/1000 for k,pairs in timers.items()}
                record.update(index=i,task=task,doc=row["doc"],block=row["block"],source=sha,
                              seconds=elapsed,device_seconds=device_seconds,hardware=hardware,
                              calls={k:len(v) for k,v in timers.items()})
                record["grades"] = grades(record["outputs"],tok,row)
                print(json.dumps(record,separators=(",",":")),file=stream,flush=True)
                print(task,i,row["doc"],row["block"],record["reason"],record["choices"],
                      record["calls"],round(elapsed,2),flush=True)


if __name__=="__main__":
    main()
