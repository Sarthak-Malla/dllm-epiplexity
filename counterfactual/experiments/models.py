"""Load the upstream LLaDA checkpoints. Check via python -m counterfactual.tests.diagnostic --inputs."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "dllm/pipelines/llada"))
from models import LLaDAModelLM
from transformers import AutoTokenizer
cache = Path.home() / ".cache/huggingface"
paths = [cache / "hub" / f"models--GSAI-ML--LLaDA-{name}/snapshots/{rev}" for name, rev in [
    ("8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    ("1.5", "84346fd91ba60252d260022201ad6fc5a3468fb2")]]


def tokenizer():
    a, b = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths]
    assert a.get_vocab() == b.get_vocab() and a.eos_token_id == b.eos_token_id == 126081
    b.add_special_tokens({"mask_token": "<|mdm_mask|>"})
    assert b.mask_token_id == 126336
    return b


def load_models(keys="AB"):
    import torch
    return {key: LLaDAModelLM.from_pretrained(
        str(path), dtype=torch.bfloat16, device_map={"": index}, local_files_only=True
    ).eval() for index, (key, path) in enumerate((k,p) for k,p in zip("AB", paths) if k in keys)}


def probabilities(model, ids, state, slots, task):
    import torch
    from ..decoding.canvas import MASK, EOS
    x = torch.tensor([ids+state], device=model.device)
    logits = model(x, attention_mask=torch.ones_like(x)).logits[0,[len(ids)+k for k in slots]].float()
    if task == "humaneval":
        logits[:,EOS] = -torch.inf
    logits[:,MASK] = -torch.inf
    return logits.softmax(-1)
