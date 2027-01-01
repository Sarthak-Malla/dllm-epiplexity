"""One-token-per-step decoding for one model or an average of two, with a chosen freedom of order.

block=1 writes strictly left to right, like an autoregressive model. A block as long as
the answer lets confidence choose any place. Nothing else changes between the two.

Imported by order_eval.py. Test from the worktree root with
    python -m pytest scripts/tests/test_order_fusion.py -q --noconftest
"""

import torch

from dllm.pipelines.tse.fusion import fuse_probabilities, logits_to_probabilities
from dllm.pipelines.tse.sampler import TSESampler
from dllm.pipelines.tse.scoring import fused_confidence
from dllm.pipelines.tse.selection import commit_tokens, generation_mask, select_positions
from dllm.pipelines.tse.utils import forward_token_logits, initialize_canvas

CHUNK = 256  # Places turned into probabilities at once, to save GPU memory.
PARTS = ("both", "place", "token")


class OrderSampler(TSESampler):
    """TSESampler that writes one token per pass and records how averaging changed each choice."""

    fuse = "both"  # both: average picks place and token. place: only the place. token: only the token.

    def _active_logits(self, model, canvas, attention_mask, active):
        device = next(model.parameters()).device
        logits = forward_token_logits(model, canvas.to(device), attention_mask.to(device))
        return logits[active.to(device)].to(self.model_a_device)

    def _choices(self, logits, allowed, suppress) -> dict:
        """Score and best token at every open place, for each model and for the average."""
        found = {}
        for start in range(0, len(logits[0]), CHUNK):
            probs = [logits_to_probabilities(x[start : start + CHUNK], allowed_tokens=allowed) for x in logits]
            if len(probs) == 2:
                probs.append(fuse_probabilities(probs[0], probs[1], 0.5))
            for name, p in zip(("a", "b", "avg"), probs):
                found.setdefault(name, []).append(fused_confidence(p, suppress))
        return {name: tuple(map(torch.cat, zip(*parts))) for name, parts in found.items()}

    @torch.no_grad()
    def sample(self, inputs, *, max_new_tokens, steps, block_size, begin_suppress_tokens=None, **_unused):
        if steps != max_new_tokens:
            raise ValueError("OrderSampler writes one token per step, so steps must equal max_new_tokens")
        if self.fuse not in PARTS:
            raise ValueError(f"fuse must be one of {PARTS}")
        tok = self.tokenizer
        prompts = [torch.as_tensor(p, dtype=torch.long, device=self.model_a_device) for p in inputs]
        canvas, attention_mask, lengths = initialize_canvas(
            prompts, max_new_tokens, tok.mask_token_id, tok.eos_token_id
        )
        models = [self.model_a] + ([self.model_b] if self.model_b is not None else [])
        ends = {i for i in (tok.eos_token_id, getattr(tok, "eot_token_id", None)) if i is not None}
        one = torch.ones(len(prompts), dtype=torch.long)
        self.records = [{"order": [], "steps": 0, "split_place": 0, "new_place": 0, "split_token": 0,
                         "new_token": 0, "agreed_new_place": 0} for _ in prompts]
        self.passes, allowed = 0, None
        for start in range(0, max_new_tokens, block_size):
            block = range(start, min(start + block_size, max_new_tokens))
            for _ in block:
                active = generation_mask(canvas, lengths, block, tok.mask_token_id)
                places = active.nonzero(as_tuple=False)
                logits = [self._active_logits(m, canvas, attention_mask, active) for m in models]
                self.passes += len(models)
                if allowed is None:
                    allowed = torch.ones(logits[0].shape[-1], dtype=torch.bool, device=self.model_a_device)
                    allowed[tok.mask_token_id] = False
                found = self._choices(logits, allowed, begin_suppress_tokens)
                pair = "avg" in found
                scores = found["avg" if pair and self.fuse != "token" else "a"][0]
                tokens = found["avg" if pair and self.fuse != "place" else "a"][1]
                where, what = select_positions(scores, tokens, places, one)
                self._record(where, what, places, found, lengths, ends)
                canvas = commit_tokens(canvas, where, what)
            # The answer is cut at its first end marker and earlier blocks are final,
            # so stopping here returns exactly the same text.
            if all(ends & set(canvas[i, n : n + block.stop].tolist()) for i, n in enumerate(lengths)):
                break
        return canvas

    def _record(self, where, what, places, found, lengths, ends) -> None:
        """Count, before the answer ends, how the written choice differs from each model's own."""
        for (row, place), token in zip(where.tolist(), what.tolist()):
            record = self.records[row]
            record["order"].append(place - lengths[row])
            if "b" not in found or token in ends:
                continue
            mine = (places[:, 0] == row).nonzero().flatten()
            here = mine[places[mine, 1] == place]
            own = {m: int(places[mine[found[m][0][mine].argmax()], 1]) for m in ("a", "b")}
            want = {m: int(found[m][1][here]) for m in ("a", "b")}
            new_place = place not in own.values()
            record["steps"] += 1
            record["split_place"] += own["a"] != own["b"]
            record["new_place"] += new_place
            record["split_token"] += want["a"] != want["b"]
            record["new_token"] += token not in want.values()
            record["agreed_new_place"] += new_place and want["a"] == want["b"]
