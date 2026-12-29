"""User-run GPU entry via counterfactual/slurm/diagnostic.sbatch."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import torch

from .models import tokenizer, load_models
from ..decoding.canvas import EOS, MASK
from ..decoding.branches import diagnose
from ..tasks.registry import SIZES, adapter


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=SIZES)
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() >= 2
    assert 0 <= args.start < args.start + args.count <= 64
    torch.manual_seed(0)
    random.seed(0)
    tok = tokenizer()
    size = SIZES[args.task]
    prepare = adapter(args.task)
    models = load_models()
    with args.out.open("x") as stream:
        for n in range(args.start,args.start+args.count):
            text, score, doc = prepare(n)
            ids = tok.encode(text)
            assert len(ids)+size <= 4096

            def predict(m,state,slots):
                model = models[m]
                x = torch.tensor([ids+state],device=model.device)
                logits = model(x, attention_mask=torch.ones_like(x)).logits[0,[len(ids)+k for k in slots]].float()
                if args.task == "humaneval":
                    logits[:,EOS] = -torch.inf
                logits[:,MASK] = -torch.inf
                return logits.softmax(-1).to(models["B"].device)

            start = time.monotonic()
            log = diagnose(predict,size,n)
            log.update(task=args.task,doc=doc,index=n,seconds=time.monotonic()-start,
                       prompt_hash=hashlib.sha256(text.encode()).hexdigest())

            def grade(s):
                prefix = s[:s.index(EOS)] if EOS in s else s
                return score(tok.decode(prefix,skip_special_tokens=True))

            log["base_grade"] = grade(log["base"])
            for trial in log["trials"]:
                trial["grades"] = {k:grade(s) for k,s in trial["outputs"].items()}
            print(json.dumps(log),file=stream,flush=True)
            print(n, doc, len(log["frames"]), len(log["trials"]), log["calls"],flush=True)


if __name__ == "__main__":
    main()
