"""Run CPU preflight with python -m counterfactual.experiments.dream --check."""
import argparse
import importlib.util
import json
import sys
import os
from pathlib import Path

import torch
from ..decoding.canvas import EOS, MASK
from ..decoding.transfer import STARTS, SHARD, run
from ..tasks.compatibility import COHORT, TASKS, SIZES, fingerprint, prompt, passes
from ..tasks.exposure import grade
from .models import load_models, probabilities, tokenizer

REVISION = "05334cb9faaf763692dcf9d8737c642be2b2a6ae"
SNAPSHOT = (Path.home() / ".cache/huggingface/hub/models--Dream-org--Dream-v0-Instruct-7B"
            / "snapshots" / REVISION)


def dream_classes():
    # Load the vendored model package without importing unrelated training pipelines.
    path = Path(__file__).resolve().parents[2] / "dllm/pipelines/dream/models"
    name = "_counterfactual_dream_models"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name,path/"__init__.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    from _counterfactual_dream_models import DreamConfig, DreamModel
    from _counterfactual_dream_models.tokenization_dream import DreamTokenizer
    return DreamConfig,DreamModel,DreamTokenizer


def assets():
    DreamConfig,_,DreamTokenizer = dream_classes()
    index = json.loads((SNAPSHOT / "model.safetensors.index.json").read_text())
    for name in set(index["weight_map"].values()):
        if (SNAPSHOT / name).stat().st_size == 0:
            raise ValueError(f"Empty shard {name}")
    tok = DreamTokenizer.from_pretrained(SNAPSHOT, local_files_only=True)
    cfg = DreamConfig.from_pretrained(SNAPSHOT, local_files_only=True)
    if tok.mask_token_id != cfg.mask_token_id or tok.eos_token_id is None:
        raise ValueError("Unexpected Dream special tokens")
    return tok


def dream_predict(model, ids, state, slots, mask):
    x = torch.tensor([ids+state],device=model.device)
    # Dream's upstream sampler right shifts its predictions by one slot.
    pos = [max(0,len(ids)+i-1) for i in slots]
    logits = model(x,use_cache=False).logits[0,pos].float()
    logits[:,mask] = -torch.inf
    return logits.softmax(-1)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--folder",type=Path)
    parser.add_argument("--first",type=int,choices=STARTS,default=0)
    args = parser.parse_args()
    dream_tok = assets()
    b_tok = tokenizer()
    data = json.loads(COHORT.read_text())
    dream_mask,dream_eos = dream_tok.mask_token_id,dream_tok.eos_token_id
    inputs = {}
    for task in TASKS:
        inputs[task] = []
        for row in data[task] if args.check else data[task][args.first:args.first+SHARD]:
            b_ids = b_tok.encode(prompt(row,"base"))
            d_ids = dream_tok.apply_chat_template(
                [{"role":"user","content":row["question"]}],tokenize=True,add_generation_prompt=True)
            if not d_ids or dream_mask in d_ids or len(d_ids)+SIZES[task]>4096:
                raise ValueError("Invalid Dream inputs")
            inputs[task].append((row,b_ids,d_ids))
    print(REVISION,dream_mask,dream_eos,fingerprint(),flush=True)
    if args.check:
        return
    if not os.getenv("SLURM_JOB_ID") or torch.cuda.device_count()<2:
        raise RuntimeError("Use counterfactual/slurm/dream.sbatch")
    if not passes("assert True") or passes("assert False"):
        raise RuntimeError("Restricted grader preflight failed")
    torch.manual_seed(0)
    b = load_models("B")["B"].requires_grad_(False)
    _,DreamModel,_ = dream_classes()
    dream = DreamModel.from_pretrained(SNAPSHOT,local_files_only=True,dtype=torch.bfloat16,
                                       device_map={"":1}).eval().requires_grad_(False)
    for task, batch in inputs.items():
        size = SIZES[task]
        with (args.folder/f"{task}.jsonl").open("x") as out:
            for index,(row,b_ids,d_ids) in enumerate(batch,args.first):
                def bp(ids,state,slots):
                    return probabilities(b,ids,state,slots,task)

                def dp(ids,state,slots):
                    return dream_predict(dream,ids,state,slots,dream_mask)

                models = dict(llada=(b_tok,b_ids,bp,MASK,{EOS}),
                              dream=(dream_tok,d_ids,dp,dream_mask,{dream_eos,dream_tok.convert_tokens_to_ids("<|im_end|>")}))
                record = dict(index=index,doc=row["doc"],revision=REVISION,source=fingerprint())
                cache = {}
                for receiver,(tok,_,_,_,stops) in models.items():
                    arms = run(receiver,models,size)
                    for arm in arms.values():
                        ids = arm["output"]
                        end = next((j for j,v in enumerate(ids) if v in stops),len(ids))
                        answer = tok.decode(ids[:end],skip_special_tokens=True)
                        if answer not in cache:
                            cache[answer] = grade(row,answer)
                        arm.update(answer=answer,grade=cache[answer])
                    record[receiver] = arms
                    print(task,index,receiver,[(k,a.get("status"),a["grade"]) for k,a in arms.items()],flush=True)
                print(json.dumps(record,separators=(",",":")),file=out,flush=True)


if __name__=="__main__":
    main()
