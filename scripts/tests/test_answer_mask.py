"""Run with python -m pytest scripts/tests/test_answer_mask.py."""

import pytest
import torch

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from dllm.pipelines.tie.sampler import _Trajectory
from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import (
    ToyTokenizer,
    _adapter,
    _logits,
    make_canvas,
    script_answers,
    token_ids,
)


@pytest.mark.parametrize("expanded", [False, True])
def test_model_native_answer_eligibility(expanded):
    """ANS-01–06, ANS-08–09 and TCC-03–05."""
    adapter = _adapter(tokenizer=ToyTokenizer(expanded=expanded))
    canvas = make_canvas(adapter, ["<mask>"] * 2, ["<mask>", "<mask>", "a", "<mask>"])
    trajectory = _Trajectory(canvas, 5)
    before = canvas.ids.clone()
    current = token_ids(adapter, ["a", "<eos>", "a", "b"])
    previous = token_ids(adapter, ["<eos>", "<eos>", "a", "<eos>"])
    # Both scored slots differ from the previous snapshot. The committed and
    # EOS-predicting slots must not affect last mean confidence or the denominator.
    position_logits = torch.zeros((canvas.ids.numel(), adapter.vocab_size))

    def forward(state):
        reasoning = token_ids(adapter, "yy" if trajectory.forwards else "xx")
        position_logits[state.reasoning] = _logits(reasoning, adapter.vocab_size)
        ids = previous if not trajectory.forwards else current
        position_logits[state.answer] = _logits(ids, adapter.vocab_size)
        if trajectory.forwards:
            # Keep the changes distinct so the exact mean identifies which slots scored.
            position_logits[state.answer.start + 3] *= 0.1
        return position_logits

    adapter.forward = forward
    sampler = TIESampler([adapter])
    sampler._step(adapter, trajectory)
    assert trajectory.score.last_top1 is None
    assert torch.equal(canvas.ids[canvas.answer], before[canvas.answer])
    sampler._step(adapter, trajectory)
    assert trajectory.score.interval_tcc == 1
    assert trajectory.score.interval_observations == 1
    probabilities = position_logits[canvas.answer].softmax(-1).max(-1).values
    assert trajectory.score.last_top1 == pytest.approx(float(probabilities[[0, 3]].mean()))
    assert torch.equal(canvas.ids[canvas.answer], before[canvas.answer])


def test_coding_cap_applies_after_current_eos_and_committed_filter():
    """ANS-07, ANS-10."""
    config = TIESamplerConfig.for_code()
    score = TrajectoryScore()
    masked = torch.tensor([True, False] + [True] * 10)
    score.observe(_logits([0] * 12), masked, eos_id=4, limit=config.answer_scoring_limit)
    # Current eligible slots start at 2. Slot 9 is included and slot 10 is excluded.
    current = _logits([4, 1] + [0] * 7 + [1, 1, 0])
    score.observe(current, masked, eos_id=4, limit=config.answer_scoring_limit)
    assert score.total == pytest.approx(1 / 8)
    assert score.observations == 1
    score.observe(_logits([4] * 12), masked, eos_id=4, limit=config.answer_scoring_limit)
    assert score.observations == 1
    assert score.total == pytest.approx(1 / 8)


def test_coding_sampler_passes_the_cap_to_tcc():
    """ANS-07 through the public sampler."""
    adapter = _adapter()
    snapshots = ["x" * 10, ["<eos>", *(["x"] * 8), "y"]]
    budgets = {"generation_length": 13, "answer_slots": 10}
    results = []
    for config in (TIESamplerConfig(**budgets), TIESamplerConfig.for_code(**budgets)):
        script_answers(adapter, snapshots)
        results.append(TIESampler([adapter], config).generate("question").selected)
    assert results[0].lineage_tcc == pytest.approx(1 / 9)
    assert results[1].lineage_tcc == 0


def test_models_assess_different_native_answer_eligibility():
    """ANS-06 with simultaneous valid and invalid TCC scores."""
    a, b = _adapter("A"), _adapter("B", ToyTokenizer(expanded=True))
    script_answers(a, [("<eos>", "<eos>")])
    script_answers(b, ["xx", "yx"])
    result = TIESampler([a, b], TIESamplerConfig(8, 2, 2, 2)).generate("question")
    assert result.relays[0].interval_tcc == (None, 0.5)
    assert result.relays[0].winner == 1


def test_reasoning_and_committed_slots_do_not_contribute_tcc():
    """TCC-03–04."""
    adapter = _adapter()
    canvas = make_canvas(adapter, ["<mask>"] * 2, ["a", "<mask>"])
    trajectory = _Trajectory(canvas, 3)

    def forward(state):
        ids = token_ids(adapter, ["x"] * len(state.ids))
        if trajectory.forwards:
            ids[state.reasoning] = token_ids(adapter, "yy")
            ids[state.answer.start] = token_ids(adapter, ["q"])[0]
        return _logits(ids, adapter.vocab_size)

    adapter.forward = forward
    sampler = TIESampler([adapter])
    sampler._step(adapter, trajectory)
    sampler._step(adapter, trajectory)
    assert trajectory.score.total == 0
    assert trajectory.score.observations == 1


def test_later_answer_block_is_scored_before_it_can_commit():
    """DEC-12 during answer decoding."""
    adapter = _adapter()
    canvas = make_canvas(adapter, ["a"], ["<mask>"] * 4)
    trajectory = _Trajectory(canvas, 4)
    script_answers(adapter, ["xxxx", "xxyy"])
    sampler = TIESampler([adapter], TIESamplerConfig(block_size=2))
    sampler._step(adapter, trajectory)
    sampler._step(adapter, trajectory)
    assert trajectory.score.total == pytest.approx(2 / 3)
    expected = token_ids(adapter, ["x", "x", "<mask>", "<mask>"])
    assert canvas.ids[canvas.answer].tolist() == expected
