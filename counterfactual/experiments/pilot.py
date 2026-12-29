"""User-run GPU entry via counterfactual/slurm/pilot.sbatch."""
import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path

import torch

from .models import tokenizer, load_models
from ..decoding.canvas import MASK
from ..decoding.first import experiment
from ..tasks.gsm8k import dataset, prompt, extract


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int)
    parser.add_argument("count", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    assert os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() >= 2
    assert 100 <= args.start < args.start + args.count * args.shards <= 356
    torch.manual_seed(0)
    tok = tokenizer()
    data = dataset()
    models = load_models()
    for index in range(args.shards):
        first = args.start + index * args.count
        path = args.output
        if args.count == 16:
            shard = (first - 100) // 16
            path = path.with_name(f"{path.stem}-shard{shard:02d}.jsonl")
        print("Starting", first, path, flush=True)
        run_shard(first, args.count, path, models, tok, data, prompt)


def run_shard(first, count, path, models, tok, data, prompt):
    with path.open("x") as output:
        for doc in range(first, first + count):
            row = data[doc]
            text = prompt(row["question"])
            ids = tok.encode(text)
            start = time.monotonic()

            def predict(key, state):
                model = models[key]
                x = torch.tensor([ids + state], device=model.device)
                logits = model(x, attention_mask=torch.ones_like(x)).logits[0, -len(state):].float()
                logits[:, MASK] = -torch.inf
                return logits.softmax(-1).to(models["B"].device)

            log = experiment(predict, doc)
            log.update(doc=doc, dataset="gsm8k-train", seconds=time.monotonic()-start,
                       prompt_hash=hashlib.sha256(text.encode()).hexdigest())
            target = row["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
            grades = {}
            for key, tokens in log["outputs"].items():
                before = tokens[:tokens.index(126081)] if 126081 in tokens else tokens
                response = tok.decode(before, skip_special_tokens=True)
                answer = re.split(r"Q:|</s>|<\|im_end\|>", response)[0]
                grades[key] = int(extract(answer) == target)
            log["grades"] = grades
            print(json.dumps(log), file=output, flush=True)
            print(doc, log["step"], grades, flush=True)


if __name__ == "__main__":
    main()
