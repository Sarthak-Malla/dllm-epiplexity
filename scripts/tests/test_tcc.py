"""Run with python -m pytest scripts/tests/test_tcc.py."""

import pytest
import torch

from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import _logits


def test_tcc_dynamic_current_mask_and_eos_filter():
    score = TrajectoryScore()
    masked = torch.ones(4, dtype=torch.bool)
    score.observe(_logits([0, 1, 4, 3]), masked, eos_id=4)
    score.observe(_logits([0, 2, 4, 3]), masked, eos_id=4)
    score.observe(_logits([0, 1, 4, 3]), masked, eos_id=4)
    assert score.total == pytest.approx(2 / 3)
    assert score.observations == 2
    score.observe(_logits([2, 1, 3, 4]), torch.tensor([False, True, True, True]), eos_id=4)
    # The earlier EOS participates when the current prediction is eligible.
    assert score.total == pytest.approx(2 / 3 + 1 / 2)
    last_top1 = score.last_top1
    score.observe(_logits([0, 4, 4, 4]), torch.zeros(4, dtype=torch.bool), eos_id=4)
    assert score.observations == 3
    assert score.last_top1 == last_top1
    restarted = score.next_interval()
    assert restarted.total == score.total
    assert restarted.interval_observations == 0
    assert restarted.previous is None


@pytest.mark.parametrize(
    ("previous", "current", "change"),
    [
        ([0, 1, 2, 3], [0, 1, 2, 3], 0),
        ([0, 1, 2, 3], [0, 5, 2, 3], 1 / 4),
        ([0, 1, 2, 3], [5, 5, 2, 3], 1 / 2),
        ([0, 1, 2, 3], [5, 5, 5, 5], 1),
        ([0, 1, 2, 3], [0, 5, 4, 3], 1 / 3),
        ([0, 1, 4, 3], [0, 1, 2, 3], 1 / 4),
        ([0, 1, 2, 3], [4, 4, 4, 4], None),
    ],
)
def test_tcc_current_normalization_fixtures(previous, current, change):
    """TCC-01–02, TCC-05–07, TCC-11–12, TCC-15–16."""
    score = TrajectoryScore()
    masked = torch.ones(4, dtype=torch.bool)
    score.observe(_logits(previous, 6), masked, eos_id=4)
    assert score.total == score.observations == 0
    score.observe(_logits(current, 6), masked, eos_id=4)
    assert score.total == pytest.approx(0 if change is None else change)
    assert score.observations == int(change is not None)
    assert masked.tolist() == [True] * 4


def test_tcc_sums_normalized_fractions_over_consecutive_pairs():
    """TCC-08–10."""
    score = TrajectoryScore()
    masked = torch.ones(4, dtype=torch.bool)
    for ids, total, count in [
        ([0, 1, 2, 3], 0, 0),
        ([0, 5, 2, 3], 1 / 4, 1),
        ([0, 5, 4, 6], 7 / 12, 2),
        ([0, 5, 4, 6], 7 / 12, 3),
    ]:
        score.observe(_logits(ids, 7), masked, eos_id=4)
        assert score.total == pytest.approx(total)
        assert score.observations == count
