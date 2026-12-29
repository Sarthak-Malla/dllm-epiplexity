"""Score saved answers by masked reconstruction under one frozen model (GPU).

Submitted by the user through scripts/crosscheck/slurms/crosscheck.slurm.sh:
    python scripts/crosscheck/score.py CANDIDATES.jsonl OUT.jsonl --model llada
Rerunning with the same arguments resumes after the last complete answer.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

MODELS = {
    "llada": ("GSAI-ML/LLaDA-8B-Instruct", "<|eot_id|>"),
    # Dream ends and pads generations with <|endoftext|>, not the chat marker.
    "dream": ("Dream-org/Dream-v0-Instruct-7B", "<|endoftext|>"),
}


def mask_groups(length: int, groups: int, span: int, seed: str) -> list[list[int]]:
    """Partition positions into shuffled short spans, hiding each position once."""
    spans = [list(range(i, min(i + span, length))) for i in range(0, length, span)]
    random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16)).shuffle(spans)
    groups = min(groups, len(spans))
    return [sorted(sum(spans[g::groups], [])) for g in range(groups)]


def join(prompt: str, answer: str) -> str:
    """Start every answer on a new line regardless of which model wrote it."""
    return answer if prompt.endswith("\n") else "\n" + answer


def expand(row: dict, model: str, encode, end_id: int, mask_id: int, groups: int, span: int):
    """Yield (answer index, condition, masked ids, positions, targets, hidden) per row."""
    texts = list(dict.fromkeys(a["text"] for a in row["answers"].values()))
    for index, text in enumerate(texts):
        if not text:
            continue
        full, null = row["prompts"][model], row["null_prompts"][model]
        if not full.endswith("\n"):
            # Keep the answer's leading newline, and so its tokens, the same.
            null = null.rstrip("\n")
        answer = encode(join(full, text)) + [end_id]
        for condition, prompt in (("full", full), ("null", null)):
            prefix = encode(prompt)
            # The seed excludes the condition so both use identical masks.
            seed = f"{row['task']}|{row['doc_id']}|{index}"
            for hidden in mask_groups(len(answer), groups, span, seed):
                ids = prefix + answer
                positions = [len(prefix) + i for i in hidden]
                for position in positions:
                    ids[position] = mask_id
                yield index, condition, ids, positions, [answer[i] for i in hidden], hidden


def batches(items: list, max_tokens: int):
    """Group rows of similar length under a padded token budget."""
    batch, longest = [], 0
    for item in sorted(items, key=lambda x: len(x[1][2])):
        longest_next = max(longest, len(item[1][2]))
        if batch and longest_next * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest_next = [], len(item[1][2])
        batch.append(item)
        longest = longest_next
    if batch:
        yield batch


def score_rows(rows: list[dict], model: str, encode, end_id, mask_id, forward, args) -> list[dict]:
    items = [(r, x) for r, row in enumerate(rows)
             for x in expand(row, model, encode, end_id, mask_id, args.groups, args.span)]
    found: dict = {}
    for batch in batches(items, args.max_tokens):
        values = forward([(x[2], x[3], x[4]) for _, x in batch])
        for (r, (index, condition, *_, hidden)), logps in zip(batch, values):
            found.setdefault((r, index, condition), {}).update(zip(hidden, logps))
    output = []
    for r, row in enumerate(rows):
        texts = list(dict.fromkeys(a["text"] for a in row["answers"].values()))
        for index, text in enumerate(texts):
            record = {"task": row["task"], "doc_id": row["doc_id"], "model": model,
                      "sources": [s for s, a in row["answers"].items() if a["text"] == text]}
            for condition in ("full", "null"):
                logps = found.get((r, index, condition), {})
                ordered = [logps[i] for i in range(len(logps))]
                if any(not math.isfinite(v) for v in ordered):
                    raise ValueError(f"Non-finite score at {row['task']} {row['doc_id']}")
                # The end token is scored separately because it reflects stopping.
                record[condition] = [round(v, 4) for v in ordered[:-1]]
                record[f"{condition}_end"] = round(ordered[-1], 4) if ordered else None
            output.append(record)
    return output


def check_tokenizer(rows: list[dict], encode, decode, mask_id: int) -> int:
    """Count answers this tokenizer cannot reproduce exactly. Reject visible masks."""
    failures = 0
    for row in rows:
        for text in {a["text"] for a in row["answers"].values()}:
            ids = encode(text)
            if mask_id in ids:
                raise ValueError(f"Mask token inside {row['task']} {row['doc_id']}")
            failures += decode(ids) != text
    return failures


def build_forward(model, pad_id: int):
    import torch

    from dllm.pipelines.tse.utils import forward_token_logits

    @torch.inference_mode()
    def forward(batch):
        width = max(len(ids) for ids, _, _ in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        attention = torch.zeros_like(ids)
        for i, (row, _, _) in enumerate(batch):
            ids[i, : len(row)] = torch.tensor(row)
            attention[i, : len(row)] = 1
        device = model.device
        logits = forward_token_logits(model, ids.to(device), attention.to(device))
        output = []
        for i, (_, positions, targets) in enumerate(batch):
            logp = logits[i, positions].float().log_softmax(-1)
            picked = logp.gather(1, torch.tensor(targets, device=device)[:, None])
            output.append(picked[:, 0].cpu().tolist())
        return output

    return forward


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--span", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--chunk", type=int, default=16)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.candidates.open()]
    settings = {"model": args.model, "end": MODELS[args.model][1], "groups": args.groups, "span": args.span,
                "candidates": hashlib.sha256(args.candidates.read_bytes()).hexdigest()}
    marker = args.out.with_suffix(".settings.json")
    if marker.exists() and json.loads(marker.read_text()) != settings:
        raise ValueError("Output was produced with different settings")
    marker.write_text(json.dumps(settings))
    done = set()
    if args.out.exists():
        # Keep whole lines only, then redo any question that was cut off.
        lines = [x for x in args.out.read_text().splitlines(keepends=True) if x.endswith("\n")]
        records = [json.loads(x) for x in lines]
        counts: dict = {}
        for record in records:
            key = record["task"], record["doc_id"]
            counts[key] = counts.get(key, 0) + 1
        need = {(r["task"], r["doc_id"]): len({a["text"] for a in r["answers"].values()}) for r in rows}
        done = {key for key, count in counts.items() if count == need[key]}
        args.out.write_text("".join(
            x for x, r in zip(lines, records) if (r["task"], r["doc_id"]) in done))
    rows = [r for r in rows if (r["task"], r["doc_id"]) not in done]
    print(f"{args.model}: {len(done)} questions done, {len(rows)} to score", flush=True)

    from types import SimpleNamespace

    from dllm.utils.models import get_model, get_tokenizer

    path, end_token = MODELS[args.model]
    model_args = SimpleNamespace(model_name_or_path=path, dtype="bfloat16")
    tokenizer = get_tokenizer(model_args)
    end_id, mask_id = tokenizer.convert_tokens_to_ids(end_token), tokenizer.mask_token_id
    if end_id is None or mask_id is None or tokenizer.decode([end_id]) != end_token:
        raise ValueError("Missing end or mask token")

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    failures = check_tokenizer(rows, encode, decode, mask_id)
    print(f"{args.model}: {failures} answers do not round-trip through the tokenizer", flush=True)
    if failures > 0.01 * sum(len(r["answers"]) for r in rows):
        raise ValueError("Too many answers change under this tokenizer")
    model = get_model(model_args).eval().requires_grad_(False)
    if model.device.type != "cuda":
        raise RuntimeError("Requires a user-launched GPU allocation")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else end_id
    forward = build_forward(model, pad_id)

    with args.out.open("a") as handle:
        for start in range(0, len(rows), args.chunk):
            for record in score_rows(rows[start : start + args.chunk], args.model, encode,
                                     end_id, mask_id, forward, args):
                handle.write(json.dumps(record) + "\n")
            handle.flush()
            print(f"{args.model} {min(start + args.chunk, len(rows))}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
