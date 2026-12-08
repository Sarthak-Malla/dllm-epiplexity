"""Run with python -m pytest scripts/tests/test_ensemble_controller.py."""

import pytest

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from tie_helpers import _adapter, _script


@pytest.mark.parametrize(
    ("steps", "interval", "rounds", "relays"),
    [
        (16, 4, 4, 3),
        (16, 8, 2, 1),
        (16, 16, 1, 0),
        (16, 32, 1, 0),
        (18, 4, 5, 4),
        (18, 16, 2, 1),
    ],
)
def test_controller_runs_exact_interval_and_no_final_assessment(
    monkeypatch, steps, interval, rounds, relays
):
    """DEC-01, DEC-13 and INT-01–04, INT-06–10."""
    adapters = [_adapter("A"), _adapter("B")]
    inputs = [_script(adapter) for adapter in adapters]
    sampler = TIESampler(adapters, TIESamplerConfig(steps + 1, 3, 4, interval))
    assess = sampler._relay
    observed = []

    def observe(trajectories, step):
        assert all(len(trace) == step for trace in inputs)
        assert all(trajectory.remaining == steps - step for trajectory in trajectories)
        observed.append(step)
        return assess(trajectories, step)

    monkeypatch.setattr(sampler, "_relay", observe)
    result = sampler.generate("question")
    assert observed == list(range(interval, steps, interval))
    assert len(result.relays) == relays
    assert 1 + len(result.relays) == rounds
    assert all(event.winner == 0 for event in result.relays)
    assert [len(trace) for trace in inputs] == [steps, steps]
    assert [candidate.forwards for candidate in result.candidates] == [steps, steps]
    assert [candidate.observations for candidate in result.candidates] == [
        steps - rounds
    ] * 2


def test_rejects_one_step_tcc_interval():
    """INT-11."""
    with pytest.raises(ValueError, match="at least two steps"):
        TIESamplerConfig(interval=1)
