"""E15 job entrypoint for counterfactual/slurm/feedback.sbatch. CPU checks via counterfactual.tests.response."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from ..analysis.runs import RESULTS, digest, save
from ..analysis.feedback import fitted
from ..decoding.response import Pair, ARMS, Bridge, generate, alternative_reads
from ..tasks.feedback import COHORT, SIZES, SEED, SHARDS, grade, fingerprint
from ..tasks.humaneval import passes
from .bridge import context, train
from .dream import REVISION, SNAPSHOT, assets, dream_classes, tokenizer
from .models import load_models, paths


def payload(pair):
    return dict(maps=pair.maps,weights={name:bridge.state_dict() for name,bridge in pair.bridges.items()})


def restore(pair,path):
    content = torch.load(path,map_location=pair.b.device,weights_only=True)
    pair.maps,pair.bridges = content["maps"],{}
    for name,params in content["weights"].items():
        width,rank = params["up.weight"].shape
        module = Bridge(width,rank).to(pair.b.device)
        module.load_state_dict(params)
        pair.bridges[name] = module.eval().requires_grad_(False)


def hardware():
    return dict(torch=str(torch.__version__),cards=[torch.cuda.get_device_name(i) for i in (0,1)],
                llada=paths[1].name,dream=REVISION,cohort=fingerprint())


def measure(pair,row,index,size):
    ctx = context(pair,row,size)
    bank = pair.maps["bank"][index%len(pair.maps["bank"])]
    arms,cache = {},{}
    alternate = None
    for name in ARMS:
        if pair.b.device.type=="cuda":
            for i in (0,1):
                torch.cuda.synchronize(i)
                torch.cuda.reset_peak_memory_stats(i)
        start = time.perf_counter()
        rec,ch = generate(ctx,name,alternative=alternate,bank=bank)
        if pair.b.device.type=="cuda":
            for i in (0,1):
                torch.cuda.synchronize(i)
            rec["peak_bytes"] = [torch.cuda.max_memory_allocated(i) for i in (0,1)]
        rec["seconds"] = time.perf_counter()-start
        if name=="llada":
            alternate = alternative_reads(ctx,rec["output"])
        answer = rec["answer"]
        if answer not in cache:
            cache[answer] = grade(row,answer)
        rec["grade"] = cache[answer]
        arms[name] = rec
    return dict(task=row["task"],doc=row["doc"],index=index,nb=len(ctx.bids),nd=len(ctx.dids),
                budget=ctx.plan,arms=arms,control_reads=1+len(alternate))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder",type=Path,required=True)
    parser.add_argument("--fit")
    args = parser.parse_args()
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<2:
        raise RuntimeError("Use the two-GPU E15 launcher")
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader unavailable")
    folder = args.folder
    m = json.loads((folder/"manifest.json").read_text())
    if m["cohort_sha256"]!=fingerprint() or bool(args.fit)!=(m["mode"]=="feedback-eval"):
        raise ValueError("Invalid E15 provenance")
    meta = hardware()
    if args.fit:
        source = fitted(RESULTS/"E15",args.fit,m)
        meta.update(fit=source.name,bridge=digest(source/"bridge.pt"))
    save(folder/"setup.json",meta)
    torch.manual_seed(SEED)
    bt,dt = tokenizer(),assets()
    b = load_models("B")["B"].eval().requires_grad_(False)
    _,model,_ = dream_classes()
    d = model.from_pretrained(SNAPSHOT,local_files_only=True,dtype=torch.bfloat16,
                              device_map={"":1}).eval().requires_grad_(False)
    pair = Pair(b,d,bt,dt)
    if not args.fit:
        start = time.perf_counter()
        diagnostics = train(pair)
        diagnostics["seconds"] = time.perf_counter()-start
        torch.save(payload(pair),folder/"bridge.pt")
        diagnostics["bridge"] = digest(folder/"bridge.pt")
        with (folder/"fit.jsonl").open("x") as out:
            out.write(json.dumps(diagnostics,allow_nan=False)+"\n")
        print("Fit completed",diagnostics["bridge"],flush=True)
        return
    restore(pair,source/"bridge.pt")
    data = json.loads(COHORT.read_text())
    first = m["first"]
    for task,size in SIZES.items():
        with (folder/f"{task}.jsonl").open("x") as out:
            for i in range(first,first+SHARDS[first]):
                item = measure(pair,data[task][i],i,size)
                out.write(json.dumps(item,separators=(",",":"),allow_nan=False)+"\n")
                out.flush()
                print(task,i,{k:v["grade"] for k,v in item["arms"].items()},flush=True)


if __name__=="__main__":
    main()
