"""Run with python -m pytest scripts/tests/test_decoding.py."""

from types import SimpleNamespace

import pytest
import torch

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from tie_helpers import _adapter, _logits


@pytest.mark.parametrize("shifted", [False, True])
def test_native_logit_alignment(shifted):
    adapter = _adapter(shifted=shifted)
    canvas = adapter.initialize_canvas("question", 7, 2)

    def raw(ids, *, use_cache):
        assert not use_cache
        return SimpleNamespace(logits=torch.arange(ids.numel()).view(1, -1, 1))

    adapter.model = raw
    expected = list(range(len(canvas.ids)))
    if shifted:
        expected = [0, *expected[:-1]]
    assert adapter.forward(canvas).flatten().tolist() == expected


def test_canvas_blocks_and_precommit_observations():
    """CAN-06, ANS-08–09 and DEC-06–12."""
    adapter = _adapter()
    canvas = adapter.initialize_canvas("question", 8, 2)
    frozen = (canvas.prompt.tolist(), canvas.delimiter.tolist())
    mask = adapter.mask_id
    token = adapter.encode("x")[0]
    steps = []

    def forward(state):
        assert (state.prompt.tolist(), state.delimiter.tolist()) == frozen
        steps.append(state.ids.tolist())
        return _logits([token] * state.ids.numel(), adapter.vocab_size)

    adapter.forward = forward
    sampler = TIESampler([adapter], TIESamplerConfig(8, 2, 2))
    candidate = sampler.generate("question").selected
    assert candidate.answer == "xx"
    assert candidate.forwards == 7
    assert candidate.observations == 6
    assert candidate.lineage_tcc == 0
    assert all(s[canvas.answer] == [mask, mask] for s in steps[:6])
    assert steps[3][canvas.reasoning] == [token, token, token, mask, mask]


def test_only_highest_confidence_active_position_is_committed():
    """CAN-06 and DEC-03–11, DEC-15."""
    from dllm.pipelines.tie.sampler import _Trajectory
    from tie_helpers import make_canvas, token_ids

    adapter = _adapter()
    canvas = make_canvas(
        adapter, ["<mask>", "<mask>", "a", "<mask>", "<mask>"], ["<mask>"]
    )
    trajectory = _Trajectory(canvas, 5)
    expected = canvas.ids.clone()
    confidences = [0.70, 0.85, 0.99, 0.40, 0.95, 0.98]
    vocab_size = adapter.vocab_size
    x = token_ids(adapter, ["x"])[0]
    logits = torch.zeros((len(canvas.ids), vocab_size))
    rows = [*range(canvas.reasoning.start, canvas.reasoning.stop), canvas.answer.start]
    for row, confidence in zip(rows, confidences):
        # Row offsets change the raw logits ranking while preserving vocabulary softmax.
        logits[row] = 10 * (len(rows) - row)
        odds = confidence * (vocab_size - 1) / (1 - confidence)
        logits[row, x] += torch.log(torch.tensor(odds))
    assert logits[rows].softmax(-1)[:, x].tolist() == pytest.approx(confidences)
    adapter.forward = lambda _: logits
    sampler = TIESampler([adapter], TIESamplerConfig(block_size=4))
    for offset in [1, 0, 3, 4, 5]:
        expected[rows[offset]] = x
        sampler._step(adapter, trajectory)
        assert torch.equal(canvas.ids, expected)
    assert trajectory.remaining == 0
