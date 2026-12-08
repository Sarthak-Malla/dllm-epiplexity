"""Run with python -m pytest scripts/tests/test_selection.py."""

import pytest

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from dllm.pipelines.tie.sampler import _Trajectory
from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import _adapter, _script, make_canvas


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        ((0.75, 0.25), 1),
        ((0.25, 1, 0.10), 2),
        ((0.25, 0.25, 0.75), 0),
        ((None, 0.75, 1), 1),
        ((None, None), None),
    ],
)
def test_intermediate_selection_orders_valid_tcc(scores, expected):
    """TCC-13–14, SEL-01–02 and SEL-08–10."""
    adapters = [_adapter(name) for name in "ABC"[: len(scores)]]
    trajectories = [
        _Trajectory(
            make_canvas(adapter, ["<mask>"], ["<mask>"]),
            2,
            TrajectoryScore(
                inherited_tcc=1 + index,
                inherited_observations=2,
                interval_tcc=score or 0.0,
                interval_observations=int(score is not None),
            ),
        )
        for index, (adapter, score) in enumerate(zip(adapters, scores))
    ]
    original_canvases = [trajectory.canvas for trajectory in trajectories]
    event = TIESampler(adapters)._relay(trajectories, step=4)
    assert event.winner == expected
    assert event.interval_tcc == scores
    if expected is not None:
        paper_scores = {i: -score for i, score in enumerate(scores) if score is not None}
        assert max(paper_scores, key=paper_scores.get) == expected
    else:
        assert [trajectory.score.total for trajectory in trajectories] == [1, 2]
        assert all(
            trajectory.canvas is original
            for trajectory, original in zip(trajectories, original_canvases)
        )


@pytest.mark.parametrize("eos", [False, True], ids=["valid", "all-invalid"])
def test_tcc_assessment_uses_no_extra_forwards(eos):
    """CROSS-10, INT-07."""
    adapters = [_adapter("A"), _adapter("B")]
    inputs = [_script(adapter, eos=eos) for adapter in adapters]
    result = TIESampler(adapters, TIESamplerConfig(9, 2, 2, 2)).generate("question")
    assert [event.step for event in result.relays] == [2, 4, 6]
    assert [event.winner for event in result.relays] == [None if eos else 0] * 3
    assert [len(trace) for trace in inputs] == [8, 8]
    assert [candidate.forwards for candidate in result.candidates] == [8, 8]
