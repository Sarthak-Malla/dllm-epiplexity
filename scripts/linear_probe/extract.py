"""User-run extraction stage: python extract.py CACHE dream|llada BATCH."""
import json
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from canvas import SHAPES, digest, load, masked


def capture(result, name, length, sites, digits):
    import torch

    layers, width = SHAPES[name]
    if len(result.hidden_states) != layers + 1:
        raise ValueError("Unexpected depth")
    offsets = [length + pos for pos in sites]
    # Drop input embeddings. The last entry includes the model's final norm.
    block = torch.stack([h[:, offsets] for h in result.hidden_states[1:]], dim=2)
    if block.size(-1) != width:
        raise ValueError("Unexpected feature width")
    # Preserve the exact bfloat16 bit pattern, including small magnitudes.
    hidden = block.bfloat16().contiguous().view(torch.uint16).cpu().numpy()
    pred = [i - int(name == "dream") for i in offsets]
    logits = result.logits[:, pred][:, :, digits].float().cpu().numpy()
    return hidden, logits


def extract(folder, name, batch):
    import torch
    import dllm

    plan, rows, key = load(folder)
    if batch < 1:
        raise ValueError("Batch size must be positive")
    args = SimpleNamespace(model_name_or_path=plan["models"][name])
    tokenizer = dllm.utils.get_tokenizer(model_args=args)
    refs = np.load(folder / f"{name}_tokens.npy")
    if digest(refs.tobytes()) != plan["token_hashes"][name]:
        raise ValueError("Changed reference IDs")
    mask = tokenizer.mask_token_id
    prompts = defaultdict(list)
    for index, row in enumerate(rows):
        ids = tokenizer.apply_chat_template([{"role": "user", "content": row["question"]}],
                                            tokenize=True, add_generation_prompt=True)
        if mask is None or mask in ids:
            raise ValueError("Unexpected mask token")
        prompts[len(ids)].append((index, ids))
    digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
    if len({ids[0] for ids in digits if len(ids) == 1}) != 10:
        raise ValueError("Expected ten distinct digit tokens")
    digit_ids = [ids[0] for ids in digits]
    model = dllm.utils.get_model(model_args=args).eval().requires_grad_(False)
    if model.device.type != "cuda":
        raise RuntimeError("Requires a user-launched GPU allocation")
    with torch.inference_mode():
        for spec in plan["states"]:
            dest = folder / spec["name"] / name
            dest.mkdir(parents=True, exist_ok=True)
            marker = dest / "complete.json"
            if marker.exists():
                if json.loads(marker.read_text())["key"] != key:
                    raise ValueError("Changed cache plan")
                continue
            sites = spec["sites"]
            print(f"{name} {spec['name']} positions={sites}", flush=True)
            canvas = masked(refs, spec, mask)
            shape = (len(sites), len(rows))
            hidden = np.lib.format.open_memmap(dest / "states.npy", "w+", dtype=np.uint16,
                                               shape=(*shape, *SHAPES[name]))
            logits = np.lib.format.open_memmap(dest / "digits.npy", "w+", dtype=np.float32,
                                               shape=(*shape, 10))
            for length, group in prompts.items():
                for start in range(0, len(group), batch):
                    indices, tokens = zip(*group[start:start + batch])
                    indices = list(indices)
                    array = np.concatenate([tokens, canvas[indices]], axis=1)
                    ids = torch.as_tensor(array, device=model.device)
                    result = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   output_hidden_states=True, return_dict=True, use_cache=False)
                    h, scores = capture(result, name, length, sites, digit_ids)
                    hidden[:, indices] = h.swapaxes(0, 1)
                    logits[:, indices] = scores.swapaxes(0, 1)
                    del result
            hidden.flush()
            logits.flush()
            del hidden, logits
            marker.write_text(json.dumps(dict(key=key, model=name, state=spec["name"])))


if __name__ == "__main__":
    extract(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
