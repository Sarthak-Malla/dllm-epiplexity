"""Tests for the order experiment. Run from the worktree root:
python -m pytest scripts/tests/test_order_fusion.py -q --noconftest
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# This worktree's own dllm package has no TSE pipeline, so the other one must come first.
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [os.environ.get("EVAL_ROOT", str(ROOT.parent / "dllm-crosscheck")), str(ROOT / "scripts" / "order_fusion")]
from dllm.pipelines.tse.sampler import TSESampler  # noqa: E402
from order_report import compare, decide, report  # noqa: E402
from order_sampler import OrderSampler  # noqa: E402

VOCAB, MASK, EOS, EOT = 12, 11, 10, 9
TOKENIZER = SimpleNamespace(mask_token_id=MASK, eos_token_id=EOS, eot_token_id=EOT, pad_token_id=EOS)
PROMPTS = [torch.tensor([1, 2, 3]), torch.tensor([4])]


class Toy(torch.nn.Module):
    """Logits depend on the place and on everything written so far."""

    def __init__(self, seed, ends=-50.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.place = torch.nn.Parameter(torch.randn(40, VOCAB, generator=g) * 2)
        self.mix = torch.nn.Parameter(torch.randn(VOCAB, VOCAB, generator=g))
        self.ends = ends

    def forward(self, canvas, attention_mask=None):
        seen = (self.mix[canvas] * attention_mask.unsqueeze(-1)).sum(1, keepdim=True)
        logits = self.place[: canvas.shape[1]] + seen
        logits[..., [EOS, EOT]] += self.ends
        return SimpleNamespace(logits=logits)


def run(a, b=None, block=8, fuse="both", **kwargs):
    sampler = OrderSampler(a, b, TOKENIZER, "cpu")
    sampler.fuse = fuse
    return sampler.sample(PROMPTS, max_new_tokens=8, steps=8, block_size=block, **kwargs), sampler


@pytest.mark.parametrize("block", [1, 4, 8])
def test_matches_the_original_sampler(block):
    a, b = Toy(1), Toy(2)
    old = TSESampler(a, b, TOKENIZER, "cpu")
    want = old.sample(PROMPTS, max_new_tokens=8, steps=8, block_size=block, selection_mode="tse")
    got = run(a, b, block)[0]
    for row, prompt in enumerate(PROMPTS):
        assert got[row, : len(prompt) + 8].tolist() == want[row, : len(prompt) + 8].tolist()


def test_block_one_is_left_to_right_and_free_order_is_not():
    a, b = Toy(1), Toy(2)
    _, left = run(a, b, 1)
    assert all(r["order"] == list(range(8)) for r in left.records)
    assert all(r["split_place"] == r["new_place"] == r["agreed_new_place"] == 0 for r in left.records)
    _, free = run(a, b, 8)
    assert all(sorted(r["order"]) == list(range(8)) for r in free.records)
    assert any(r["order"] != list(range(8)) for r in free.records)


def test_average_can_write_where_neither_model_would():
    class Fixed(torch.nn.Module):
        def __init__(self, tops):
            super().__init__()
            self.tops = torch.nn.Parameter(torch.tensor(tops))

        def forward(self, canvas, attention_mask=None):
            # Token 5 is best everywhere for both models. Only the confidence differs by place.
            logits = torch.full((*canvas.shape, VOCAB), 0.0)
            for i, top in enumerate(self.tops.tolist()):
                rest = VOCAB - 2
                logits[:, 1 + i, 5] = torch.log(torch.tensor(top * rest / (1 - top)))
            return SimpleNamespace(logits=logits)

    a, b = Fixed([0.9, 0.2, 0.6]), Fixed([0.2, 0.9, 0.6])
    sampler = OrderSampler(a, b, TOKENIZER, "cpu")
    out = sampler.sample([torch.tensor([1])], max_new_tokens=3, steps=3, block_size=3)
    assert out[0, 1:].tolist() == [5, 5, 5]
    record = sampler.records[0]
    assert record["order"][0] == 2 and record["agreed_new_place"] >= 1 and record["new_token"] == 0


def test_ablation_arms():
    a, b = Toy(1), Toy(2)
    single, alone = run(a)
    # With one place open, averaging only the place changes nothing.
    assert run(a, b, 1, "place")[0].tolist() == run(a, block=1)[0].tolist()
    assert run(a, b, 1, "token")[0].tolist() == run(a, b, 1)[0].tolist()
    # A model averaged with itself is that model, in every mode.
    for fuse in ("both", "place", "token"):
        assert run(a, a, 8, fuse)[0].tolist() == single.tolist()
    assert alone.passes == 8 and run(a, b)[1].passes == 16
    with pytest.raises(ValueError):
        run(a, b, fuse="x")


def test_early_finish_keeps_the_answer():
    def answer(canvas):
        rows = [canvas[i, len(p) : len(p) + 8].tolist() for i, p in enumerate(PROMPTS)]
        return [r[: next(i for i, t in enumerate(r) if t in (EOS, EOT))] for r in rows]

    a, b = Toy(1, 3.0), Toy(2, 3.0)
    got, sampler = run(a, b, 1)
    old = TSESampler(a, b, TOKENIZER, "cpu")
    want = old.sample(PROMPTS, max_new_tokens=8, steps=8, block_size=1, selection_mode="tse")
    assert sampler.passes < 16 and answer(got) == answer(want)


def test_suppression_delays_end_markers_only_in_free_order():
    a = Toy(1, 3.0)
    plain, held = run(a)[1], run(a, begin_suppress_tokens=[EOS, EOT])[1]
    assert plain.records[0]["order"] != held.records[0]["order"]
    assert run(a, block=1)[0].tolist() == run(a, block=1, begin_suppress_tokens=[EOS, EOT])[0].tolist()


def test_steps_must_equal_length():
    with pytest.raises(ValueError):
        OrderSampler(Toy(1), None, TOKENIZER, "cpu").sample(PROMPTS, max_new_tokens=8, steps=4, block_size=8)


def arm(rights, **extra):
    zero = dict.fromkeys(("split_place", "new_place", "split_token", "new_token", "agreed_new_place"), 0)
    return {i: {"right": r, "text": "x" * 60, "seconds": 1.0, "steps": 1, **zero, **extra} for i, r in enumerate(rights)}


def test_compare_counts_shared_losses_and_gain():
    out = compare(arm([1, 1, 1, 0]), arm([1, 1, 0, 0]), arm([1, 0, 1, 1]))
    assert (out["both_right"], out["both_right_lost"], out["either_right"]) == (2, 1, 3)
    assert (out["vs_better"]["fixes"], out["vs_better"]["breaks"]) == (1, 1)
    with pytest.raises(ValueError):
        compare(arm([1]), arm([1, 1]), arm([1, 1]))


@pytest.mark.parametrize("left_lost, free_lost, left_fixes, verdict", [
    (range(0, 2), range(0, 20), 0, "supported"),
    (range(0, 20), range(0, 20), 0, "rejected"),
    (range(0, 20), range(0, 2), 5, "rejected"),
    (range(0, 16), range(0, 20), 0, "unclear"),
    # Five losses against none is p = .06.
    (range(0, 0), range(0, 5), 0, "unclear"),
])
def test_decision(left_lost, free_lost, left_fixes, verdict):
    def runs(lost, fixes):
        # Questions 0 to 99: both models right. 100 to 109: both wrong, and fusion may fix some.
        single = arm([1] * 100 + [0] * 10)
        return {"a": single, "b": single, "fusion": arm([i not in lost for i in range(100)] + [i < fixes for i in range(10)])}

    out = decide(runs(left_lost, left_fixes), runs(free_lost, 0))
    assert out["shared_right"] == 100 and out["verdict"] == verdict


def test_decision_uses_only_questions_right_under_both_orders():
    left = {"a": arm([1, 1]), "b": arm([1, 1]), "fusion": arm([1, 0])}
    free = {"a": arm([1, 0]), "b": arm([1, 1]), "fusion": arm([0, 1])}
    out = decide(left, free)
    assert (out["shared_right"], out["lost"]) == (1, {"left": 0, "free": 1})


def test_report_grades_saved_runs_and_waits_for_missing_arms(tmp_path):
    def write(order, name, texts):
        folder = tmp_path / order / name
        folder.mkdir(parents=True)
        rows = arm([0] * len(texts))
        (folder / "rows.jsonl").write_text("".join(json.dumps({"doc_id": i, **rows[i], "text": t}) + "\n" for i, t in enumerate(texts)))
        (folder / "samples_x.jsonl").write_text("".join(
            json.dumps({"doc_id": i, "doc": {"answer": "work\n#### 1,200"}}) + "\n" for i in range(len(texts))))

    for name in ("a", "b", "fusion"):
        write("left", name, ["The answer is $1,200.", "The answer is 7."])
    assert "decision" not in report("gsm8k", tmp_path)
    for name in ("a", "b", "fusion"):
        write("free", name, ["The answer is 1200" if name != "fusion" else "The answer is 5", "none"])
    out = report("gsm8k", tmp_path)
    assert out["left"]["fusion"]["correct"] == {"a": 1, "b": 1, "fusion": 1}
    assert out["free"]["fusion"]["both_right_lost"] == 1 and out["decision"]["lost"] == {"left": 0, "free": 1}


def test_harness_resumes_and_sets_suppression(tmp_path, monkeypatch):
    import order_eval
    from lm_eval.utils import simple_parse_args_string

    def load_models(self, **kwargs):
        assert "begin_suppress_tokens" not in kwargs and kwargs["steps"] == kwargs["max_new_tokens"] == 8
        self.config = SimpleNamespace(max_new_tokens=8, steps=8, block_size=kwargs["block_size"], begin_suppress_tokens=None)
        self.sampler, self.batch_size, self.calls = TSESampler(Toy(1), Toy(2), TOKENIZER, "cpu"), 2, 0

    def encode(self, contexts):
        self.calls += 1
        return [PROMPTS[int(c) % 2] for c in contexts], {}

    monkeypatch.setattr(order_eval.TSEEvalHarness, "__init__", load_models)
    monkeypatch.setattr(order_eval.TSEEvalHarness, "_encode_prompts", encode)
    monkeypatch.setattr(order_eval.TSEEvalHarness, "_decode_outputs",
                        lambda self, canvas, prompts, options: [str(row.tolist()) for row in canvas])
    rows = tmp_path / "rows.jsonl"
    # The launcher's argument string, read by lm-eval's own parser.
    args = simple_parse_args_string(f"rows={rows},fuse=both,max_new_tokens=8,steps=8,block_size=8,begin_suppress_tokens=[9;10]")
    requests = [SimpleNamespace(doc_id=i, args=(str(i), {"until": []})) for i in range(6)]
    first = order_eval.OrderHarness(**args)
    assert first.config.begin_suppress_tokens == [9, 10] and first.sampler.fuse == "both"
    want = first.generate_until(requests)
    lines = rows.read_text().splitlines(keepends=True)
    assert len(want) == len(lines) == 6 and first.calls == 3
    rows.write_text("".join(lines[:2]))
    again = order_eval.OrderHarness(**args)
    assert again.generate_until(requests) == want and again.calls == 2
    with pytest.raises(ValueError):
        order_eval.OrderHarness(**args).generate_until(requests[1:])
