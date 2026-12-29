"""User-run E09e/f via counterfactual/slurm/timing.sbatch. Use --check for CPU inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from ..analysis.landscape import load, SHARDS
from ..analysis.runs import save
from ..tasks.registry import landscape_adapter, SIZES


def inputs(task, batch, tok):
    prepare = landscape_adapter(task)
    for r in batch:
        text, score, doc = prepare(r["index"])
        ids = tok.encode(text)
        if (doc!=r["doc"] or hashlib.sha256(text.encode()).hexdigest()!=r["prompt_hash"]
                or len(ids)+SIZES[task]>4096):
            raise ValueError(f"Input mismatch for {task} {doc}")
        yield r,ids,score


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--folder",type=Path)
    parser.add_argument("--first",type=int,choices=SHARDS,default=0)
    args = parser.parse_args()
    from .models import tokenizer, load_models, probabilities
    from ..decoding.canvas import EOS
    from ..decoding.timing import replay
    import torch
    data, sources, fingerprint = load("full",None)
    tok = tokenizer()
    if args.check:
        for task,batch in data.items():
            print(task,sum(1 for _ in inputs(task,batch,tok)),"matched prompts")
        return
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count()<1:
        raise RuntimeError("Use the Slurm launcher")
    save(args.folder/"reference.json",dict(inputs=sources,fingerprint=fingerprint))
    torch.manual_seed(0)
    model = load_models("B")["B"]
    with torch.inference_mode():
        for task,batch in data.items():
            subset = batch[args.first:args.first+SHARDS[args.first]]
            with (args.folder/f"{task}.jsonl").open("x") as stream:
                for r,ids,score in inputs(task,subset,tok):
                    def predict(state,slots):
                        return probabilities(model,ids,state,slots,task)

                    def grade(state):
                        prefix = state[:state.index(EOS)] if EOS in state else state
                        return score(tok.decode(prefix,skip_special_tokens=True))

                    started = time.monotonic()
                    record = replay(r,predict,grade)
                    record.update({k:r[k] for k in ("task","index","doc","prompt_hash")})
                    record["seconds"] = time.monotonic()-started
                    print(json.dumps(record,separators=(",",":")),file=stream,flush=True)
                    print(task,r["index"],r["doc"],len(record["trials"]),record["calls"],flush=True)


if __name__ == "__main__":
    main()
