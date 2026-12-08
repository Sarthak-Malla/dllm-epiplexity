"""Run with python -m pytest scripts/tests/test_tie_integration.py."""

import torch

from dllm.pipelines.tie.adapter import DiffusionModelAdapter


class ToyTokenizer:
    def __init__(self, *, expanded=False):
        self.tokens = (
            ["<p>", "<eot>", "<eos>", "<mask>", "\n", "Answer:", "x", "y", "a", "b"]
            if expanded
            else ["<mask>", "<eos>", "<eot>", "<p>", "\nAnswer:", "x", "y", "ab", "a", "b"]
        )
        self.tokens += ["\n```python\n", "\n", " ", "hello", "return", "你", "好", "q", "z"]
        self.tokens = list(dict.fromkeys(self.tokens))
        self.mask_token_id = self.tokens.index("<mask>")
        self.eos_token_id = self.tokens.index("<eos>")
        self.eot_token_id = self.tokens.index("<eot>")
        self.all_special_ids = [
            self.tokens.index(text) for text in ("<mask>", "<eos>", "<eot>", "<p>")
        ]

    def __len__(self):
        return len(self.tokens)

    def get_vocab(self):
        return {text: i for i, text in enumerate(self.tokens)}

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize and add_generation_prompt and messages[0]["role"] == "user"
        return [self.tokens.index("<p>")]

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        result = []
        while text:
            match = max((t for t in self.tokens if text.startswith(t)), key=len)
            result.append(self.tokens.index(match))
            text = text[len(match) :]
        return result

    def decode(self, ids, **kwargs):
        return "".join(self.tokens[token] for token in ids)


def _adapter(name="llada", tokenizer=None, *, shifted=False, limit=64):
    return DiffusionModelAdapter(
        name, None, tokenizer or ToyTokenizer(), "cpu", right_shift_logits=shifted,
        context_limit=limit,
    )


def _logits(ids, vocab=5):
    return torch.nn.functional.one_hot(torch.tensor(ids), vocab).float() * 10


def _script(adapter, *, fluctuate=False, eos=False, strength=10):
    steps = []

    def forward(canvas):
        steps.append(canvas.ids.tolist())
        x, y = adapter.encode("x"), adapter.encode("y")
        prediction = x[0] if fluctuate else y[0]
        logits = _logits([prediction] * canvas.ids.numel(), adapter.vocab_size)
        if eos:
            logits[canvas.answer] = _logits(
                [adapter.eos_id] * (canvas.answer.stop - canvas.answer.start),
                adapter.vocab_size,
            )
        elif fluctuate and len(steps) % 2 == 0:
            logits[canvas.answer] = _logits(
                [y[0]] * (canvas.answer.stop - canvas.answer.start), adapter.vocab_size
            )
        return logits * strength / 10

    adapter.forward = forward
    return steps


def token_ids(adapter, tokens):
    vocab = adapter.tokenizer.get_vocab()
    return [vocab[token] for token in tokens]


def make_canvas(adapter, reasoning, answer, *, prompt=("<p>",)):
    from dllm.pipelines.tie.canvas import Canvas

    return Canvas.build(
        adapter.tensor(token_ids(adapter, prompt)),
        adapter.tensor(token_ids(adapter, reasoning)),
        adapter.tensor(adapter.encode("\nAnswer:")),
        adapter.tensor(token_ids(adapter, answer)),
    )


def script_answers(adapter, snapshots, *, reasoning="x", strength=10):
    """Script aligned logits and capture a copy of every pre-commit canvas."""
    inputs = []

    def forward(canvas):
        inputs.append(canvas.ids.tolist())
        answer = snapshots[min(len(inputs) - 1, len(snapshots) - 1)]
        assert len(answer) == canvas.answer.stop - canvas.answer.start
        ids = token_ids(adapter, [reasoning] * canvas.ids.numel())
        ids[canvas.answer] = token_ids(adapter, answer)
        return _logits(ids, adapter.vocab_size) * (strength / 10)

    adapter.forward = forward
    return inputs
