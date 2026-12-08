"""Run with python -m pytest scripts/tests/test_homogeneous_relay.py."""

import torch

from dllm.pipelines.tie import TIESampler
from dllm.pipelines.tie.sampler import _Trajectory
from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import _adapter, _logits, make_canvas, token_ids


def test_relay_replaces_generated_regions_and_preserves_model_state():
    """REL-01–12."""
    first, second = _adapter("A"), _adapter("B")
    recipient_prompt = ("<p>", "q")
    winner = make_canvas(first, ["x", "<mask>", "a"], ["<mask>", "b"])
    loser = make_canvas(
        second, ["y", "a", "<mask>"], ["<mask>", "a"], prompt=recipient_prompt
    )
    saved_winner = winner.ids.clone()
    expected_loser = make_canvas(
        second, ["x", "<mask>", "a"], ["<mask>", "b"], prompt=recipient_prompt
    )
    states = [
        _Trajectory(winner, 2, TrajectoryScore(interval_observations=1)),
        _Trajectory(loser, 2, TrajectoryScore(interval_tcc=1, interval_observations=1)),
    ]
    for adapter in (first, second):
        adapter.model = torch.nn.Embedding.from_pretrained(torch.ones(1, 1))
    parameters = [
        {name: value.clone() for name, value in adapter.model.state_dict().items()}
        for adapter in (first, second)
    ]
    sampler = TIESampler([first, second])
    assert sampler._relay(states, step=2).winner == 0
    assert torch.equal(winner.ids, saved_winner)
    assert torch.equal(states[0].canvas.ids, saved_winner)
    assert torch.equal(states[1].canvas.ids, expected_loser.ids)
    assert states[1].canvas.reasoning == expected_loser.reasoning
    assert states[1].canvas.answer == expected_loser.answer
    assert states[0].canvas.ids.data_ptr() != states[1].canvas.ids.data_ptr()
    assert states[1].canvas.ids.data_ptr() != loser.ids.data_ptr()

    def forward(canvas):
        assert torch.equal(canvas.ids, expected_loser.ids)
        return _logits(token_ids(second, ["y"] * len(canvas.ids)), second.vocab_size)

    second.forward = forward
    sampler._step(second, states[1])
    assert torch.equal(states[0].canvas.ids, saved_winner)
    receiver = states[1].canvas
    assert receiver.ids[receiver.reasoning.start + 1] == token_ids(second, ["y"])[0]
    for adapter, before in zip((first, second), parameters):
        assert all(
            torch.equal(value, before[name])
            for name, value in adapter.model.state_dict().items()
        )
