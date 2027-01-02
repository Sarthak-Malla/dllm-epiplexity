"""Hide part of each disputed draft and let one frozen model refill it (GPU).

Submitted by the user through scripts/conversion/slurms/conversion.slurm.sh:
    python scripts/conversion/refill.py CANDIDATES.jsonl OUT.jsonl --model dream
Each model refills the other model's draft (the test) and its own draft (the
control). Rerunning with the same arguments resumes after the last whole line.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conversion import cut, extract, hide  # noqa: E402

MODELS = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", ("<|eot_id|>", "<|endoftext|>")),
    "dream": ("Dream-org/Dream-v0-Instruct-7B", ("<|endoftext|>", "<|im_end|>")),
}


def build(row: dict, draft: str, model: str, encode, args) -> dict:
    """Place one partly hidden draft after the refilling model's own prompt."""
    source = row["drafts"][draft]
    prompt = encode(row["prompts"][model])
    tokens, hidden, tail = hide(source["text"], source["key"], encode, args.ratio, args.answer_slots,
                                f"{args.seed}|{row['doc_id']}|{draft}")
    size = max(hidden) + 1
    return {"doc_id": row["doc_id"], "draft": draft, "start": len(prompt), "tail": tail, "size": size,
            "hidden": hidden, "ids": prompt + tokens + [0] * (size - len(tokens))}


def refill(items: list[dict], forward, mask_id: int, pad_id: int, end_ids, block: int, per_step: int) -> list[dict]:
    """Greedy low-confidence decoding, block by block, as in the original runs.

    Each row works on its own first unfinished block and commits its per_step most
    confident tokens. End tokens are only allowed in the free slots at the end.
    """
    import torch

    width = max(len(item["ids"]) for item in items)
    ids = torch.full((len(items), width), pad_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    for i, item in enumerate(items):
        ids[i, : len(item["ids"])] = torch.tensor(item["ids"])
        attention[i, : len(item["ids"])] = 1
        ids[i, [item["start"] + p for p in item["hidden"]]] = mask_id
    left = [sorted(item["hidden"]) for item in items]
    passes = [0] * len(items)
    while any(left):
        logits = forward(ids, attention)
        for i, item in enumerate(items):
            if not left[i]:
                continue
            passes[i] += 1
            now = [p for p in left[i] if p // block == left[i][0] // block]
            scores = logits[i, [item["start"] + p for p in now]].float()
            scores[:, mask_id] = -torch.inf
            for r, position in enumerate(now):
                if position < item["tail"]:
                    scores[r, list(end_ids)] = -torch.inf
            confidence, token = scores.softmax(-1).max(-1)
            for r in confidence.topk(min(per_step, len(now))).indices.tolist():
                ids[i, item["start"] + now[r]] = token[r].item()
                left[i].remove(now[r])
    return [{"tokens": ids[i, item["start"] : item["start"] + item["size"]].tolist(), "passes": passes[i]}
            for i, item in enumerate(items)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--ratio", type=float, default=0.5)
    parser.add_argument("--answer-slots", type=int, default=16)
    parser.add_argument("--block", type=int, default=16)
    parser.add_argument("--per-step", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261228)
    args = parser.parse_args()

    settings = {k: v for k, v in vars(args).items() if k not in ("candidates", "out", "batch")}
    settings["candidates"] = hashlib.sha256(args.candidates.read_bytes()).hexdigest()
    marker = args.out.with_suffix(".settings.json")
    if marker.exists() and json.loads(marker.read_text()) != settings:
        raise ValueError("Output was produced with different settings")
    marker.write_text(json.dumps(settings))
    done = set()
    if args.out.exists():
        lines = [x for x in args.out.read_text().splitlines(keepends=True) if x.endswith("\n")]
        args.out.write_text("".join(lines))
        done = {(r["doc_id"], r["draft"]) for r in map(json.loads, lines)}

    from types import SimpleNamespace

    import torch

    from dllm.pipelines.tse.utils import forward_token_logits
    from dllm.utils.models import get_model, get_tokenizer

    path, end_tokens = MODELS[args.model]
    model_args = SimpleNamespace(model_name_or_path=path, dtype="bfloat16")
    tokenizer = get_tokenizer(model_args)
    mask_id, end_ids = tokenizer.mask_token_id, tokenizer.convert_tokens_to_ids(list(end_tokens))
    if mask_id is None or [tokenizer.decode([i]) for i in end_ids] != list(end_tokens):
        raise ValueError("Missing end or mask token")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_ids[0]

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    items = [build(row, draft, args.model, encode, args)
             for row in map(json.loads, args.candidates.open()) if row["dispute"]
             for draft, source in row["drafts"].items()
             if source["usable"] and (row["doc_id"], draft) not in done]
    # Batch rows that need a similar number of steps.
    items.sort(key=lambda item: sum(-(-n // args.per_step) for n in Counter(p // args.block for p in item["hidden"]).values()))
    print(f"{args.model}: {len(done)} refills done, {len(items)} to do", flush=True)
    model = get_model(model_args).eval().requires_grad_(False)
    if model.device.type != "cuda":
        raise RuntimeError("Requires a user-launched GPU allocation")

    @torch.no_grad()
    def forward(ids, attention):
        return forward_token_logits(model, ids.to(model.device), attention.to(model.device))

    with args.out.open("a") as handle:
        for start in range(0, len(items), args.batch):
            batch = items[start : start + args.batch]
            results = refill(batch, forward, mask_id, pad_id, end_ids, args.block, args.per_step)
            for item, result in zip(batch, results):
                ends = [p for p in range(item["tail"], item["size"]) if result["tokens"][p] in end_ids]
                text = cut(tokenizer.decode(result["tokens"][: ends[0] if ends else None], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False))
                handle.write(json.dumps({
                    "doc_id": item["doc_id"], "draft": item["draft"], "filler": args.model, "key": extract(text),
                    "passes": result["passes"], "hidden": len(item["hidden"]), "size": item["size"], "text": text}) + "\n")
            handle.flush()
            print(f"{args.model} {min(start + args.batch, len(items))}/{len(items)}", flush=True)


if __name__ == "__main__":
    main()
