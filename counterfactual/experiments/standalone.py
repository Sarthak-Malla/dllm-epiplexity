"""CPU check with python -m counterfactual.experiments.standalone REPORT --check."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

from ..analysis.complement import check_prompt, references
from ..analysis.runs import RESULTS, save
from ..tasks.registry import adapter, SIZES


def prepare(report):
    prompts = {}
    for task, batch in references(RESULTS, report).items():
        get = adapter(task)
        prompts[task] = []
        for index, ref in enumerate(batch):
            text, score, doc = get(index)
            sha = hashlib.sha256(text.encode()).hexdigest()
            check_prompt(ref, task, index, doc, sha)
            prompts[task].append((text, score, dict(task=task,index=index,doc=doc,prompt_hash=sha)))
        print(task, len(batch), "matched E02 prompts", flush=True)
    return prompts


def generate(prompts, folder):
    import torch
    from .models import tokenizer, load_models, probabilities
    from ..decoding.branches import standalone
    from ..decoding.canvas import EOS
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count() < 1:
        raise RuntimeError("Use the standalone Slurm launcher")
    torch.manual_seed(0)
    random.seed(0)
    tok = tokenizer()
    with torch.inference_mode():
        model = load_models("A")["A"]
        for task, batch in prompts.items():
            with (folder/f"{task}.jsonl").open("x") as stream:
                for text, score, row in batch:
                    ids = tok.encode(text)
                    if len(ids)+SIZES[task] > 4096:
                        raise ValueError("Prompt too long")
                    start = time.monotonic()
                    output, calls = standalone(
                        lambda state,slots: probabilities(model, ids, state, slots, task), SIZES[task])
                    seconds = time.monotonic()-start
                    prefix = output[:output.index(EOS)] if EOS in output else output
                    grade = int(score(tok.decode(prefix, skip_special_tokens=True)))
                    row.update(output=output,calls=calls,seconds=seconds,grade=grade)
                    print(json.dumps(row), file=stream, flush=True)
                    print(task, row["index"], row["doc"], calls, grade, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--folder", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    reference = {k:report[k] for k in ("scope","inputs","source_versions")}
    prompts = prepare(reference)
    if args.folder:
        save(args.folder/"reference.json", reference)
        generate(prompts, args.folder)
