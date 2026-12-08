"""Run with python -m pytest scripts/tests/test_history.py."""

import torch

from dllm.pipelines.tie import TIESampler
from dllm.pipelines.tie.sampler import _Trajectory
from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import _adapter, _logits, make_canvas, token_ids


def test_relay_resets_interval_and_inherits_only_winning_lineage():
    """HIS-01–07."""
    adapters = [_adapter(name) for name in "AB"]
    trajectories = [
        _Trajectory(
            make_canvas(adapter, ["<mask>"] * 4, ["<mask>"] * 4),
            8,
            TrajectoryScore(
                interval_tcc=tcc,
                interval_observations=2,
                previous=torch.tensor(token_ids(adapter, "xxxx")),
                last_top1=0.9,
            ),
        )
        for adapter, tcc in zip(adapters, (0.5, 1.5))
    ]
    sampler = TIESampler(adapters)
    assert sampler._relay(trajectories, step=3).winner == 0

    for adapter, trajectory, final_ids in zip(adapters, trajectories, ("xxxy", "xyyy")):
        score = trajectory.score
        assert (score.interval_tcc, score.interval_observations) == (0, 0)
        assert (score.inherited_tcc, score.inherited_observations) == (0.5, 2)
        assert score.previous is None
        assert score.last_top1 is None
        mask = torch.ones(4, dtype=torch.bool)
        initial_logits = _logits(token_ids(adapter, "yyyy"), adapter.vocab_size)
        score.observe(initial_logits, mask, adapter.eos_id)
        assert (score.total, score.observations) == (0.5, 2)
        final_logits = _logits(token_ids(adapter, final_ids), adapter.vocab_size)
        score.observe(final_logits, mask, adapter.eos_id)
    assert [t.score.interval_tcc for t in trajectories] == [0.75, 0.25]
    assert [t.score.total for t in trajectories] == [1.25, 0.75]
    assert sampler._relay(trajectories, step=5).winner == 1
    assert [t.score.total for t in trajectories] == [0.75, 0.75]
    assert [t.score.observations for t in trajectories] == [3, 3]
