"""Test Phase-7 adaptive candidate construction and size-aware scoring.

Run on a compute node with:
    source /home/sarthak.malla/.zshrc
    conda activate /home/sarthak.malla/.conda/envs/dllm
    export PYTHONPATH=/home/sarthak.malla/dllm-selection-ensemble
    srun -p "$PARTITION" --quotatype="$QUOTATYPE" --ntasks=1 --cpus-per-task=2 --time=00:15:00 python -m pytest /home/sarthak.malla/dllm-selection-ensemble/scripts/tests/test_adaptive_cardinality.py -v
"""

import pytest
import torch

from dllm.core.samplers import adaptive_cardinality
from dllm.core.samplers.adaptive_cardinality import (
    _construct_stopped_soft_full_subset,
    apply_size_aware_scoring,
    generate_joint_k_dependency_candidates,
    generate_stopped_soft_full_candidates,
    parse_action_sizes,
)
from dllm.core.samplers.batched_lookahead import BatchedLookaheadOutput
from dllm.core.samplers.candidates import CandidateBatch
from dllm.core.samplers.parallel_candidates import (
    initialize_committed_anchor_state,
    record_committed_anchors,
)


def _conflicted_four_position_case():
    """Return a case where the safe soft-full prefix has size two."""
    dependency = torch.zeros((1, 4, 4), dtype=torch.float32)
    dependency[0, 0, 1] = 4.0
    dependency[0, 1, 0] = 3.0
    dependency[0, 2, 3] = 2.0
    dependency[0, 3, 2] = 1.0
    entropy = torch.ones((1, 4), dtype=torch.float32)
    confidence = torch.zeros((1, 4), dtype=torch.float32)
    eligible = torch.ones((1, 4), dtype=torch.bool)
    return dependency, entropy, confidence, eligible


def _asymmetric_seed_case():
    """Separate incoming influence from outgoing utility and own entropy."""
    dependency = torch.zeros((1, 5, 5), dtype=torch.float32)
    dependency[0, 0, 1] = 4.0
    dependency[0, 2, 1] = 3.0
    dependency[0, 1, 3] = 0.5
    entropy = torch.tensor([[1.0, 3.0, 1.0, 0.1, 1.0]])
    confidence = torch.tensor([[0.95, 0.6, 0.7, 0.8, 0.5]])
    eligible = torch.ones((1, 5), dtype=torch.bool)
    return dependency, entropy, confidence, eligible


def _variable_size_candidate_batch() -> CandidateBatch:
    """Build one k=1 and one k=2 action over the same two positions."""
    masks = torch.tensor(
        [[[True, False]], [[True, True]]],
        dtype=torch.bool,
    )
    return CandidateBatch(
        candidate_masks=masks,
        names=("k1", "k2"),
        proposal_scores=torch.tensor([[1.0], [2.0]]),
        seed_anchors=torch.tensor([[0], [0]]),
        selected_positions=torch.tensor([[[0, -1]], [[0, 1]]]),
        mean_within_set_dependency=torch.zeros((2, 1)),
        candidate_valid=torch.ones((2, 1), dtype=torch.bool),
        eligible_mask=torch.ones((1, 2), dtype=torch.bool),
        requested_k=torch.tensor([2]),
        clipped_k=torch.tensor([2]),
        metadata=({"source": "k1"}, {"source": "k2"}),
        generation_seed=0,
        configuration={"variable": True},
        action_sizes=torch.tensor([[1], [2]]),
    )


def _lookahead(candidates: CandidateBatch, scores: tuple[float, float]):
    """Build an aligned raw lookahead result for controlled rescoring."""
    raw = torch.tensor(scores, dtype=torch.float32).unsqueeze(-1)
    return BatchedLookaheadOutput(
        metric="entropy_drop",
        scores=raw,
        base_metric_sums=torch.zeros_like(raw),
        lookahead_metric_sums=torch.zeros_like(raw),
        heldout_counts=torch.tensor([[1], [0]]),
        best_index=torch.tensor([1]),
        best_score=raw[1].clone(),
        best_mask=candidates.candidate_masks[1].clone(),
        best_names=("k2",),
        best_metadata=(candidates.metadata[1],),
        model_calls=2,
        candidate_chunk_size=1,
    )


def _scalar_stopped_subset_reference(
    *,
    seed,
    eligible_positions,
    maximum_action_size,
    utility,
    entropy,
    confidence,
    conflict,
    conflict_penalty,
    stopping_rule,
    utility_threshold,
    entropy_budget,
):
    """Reproduce the original scalar implementation for parity tests."""
    selected = [seed]
    marginals = [float(utility[seed])]
    cumulative_entropy = float(entropy[seed])
    stop_reason = "maximum_action_size"
    while len(selected) < maximum_action_size:
        remaining = [
            position
            for position in eligible_positions
            if position not in selected
        ]
        if not remaining:
            stop_reason = "eligible_exhausted"
            break
        marginal = torch.full_like(utility, -torch.inf)
        for position in remaining:
            risk = 1.0 - torch.minimum(
                confidence[position], confidence[selected]
            )
            penalty = (conflict[position, selected] * risk).sum()
            marginal[position] = utility[position] - conflict_penalty * penalty
        chosen = max(
            remaining,
            key=lambda position: (float(marginal[position]), -position),
        )
        chosen_marginal = float(marginal[chosen])
        if stopping_rule == "marginal_utility" and (
            chosen_marginal <= utility_threshold
        ):
            stop_reason = "marginal_utility_threshold"
            break
        if stopping_rule == "entropy_budget" and (
            cumulative_entropy + float(entropy[chosen]) > entropy_budget
        ):
            stop_reason = "entropy_budget"
            break
        selected.append(chosen)
        marginals.append(chosen_marginal)
        cumulative_entropy += float(entropy[chosen])
    return selected, marginals, stop_reason


def test_action_size_parser_requires_sorted_unique_positive_sizes():
    assert parse_action_sizes("1|2|4") == (1, 2, 4)
    assert parse_action_sizes((1, 3)) == (1, 3)
    for invalid in ("", "1|1", "2|1", "0|1", "one|two"):
        with pytest.raises((TypeError, ValueError)):
            parse_action_sizes(invalid)


def test_marginal_stopping_guarantees_one_and_accepts_safe_second_position():
    dependency, entropy, confidence, eligible = _conflicted_four_position_case()
    singleton = generate_stopped_soft_full_candidates(
        dependency,
        entropy,
        confidence,
        eligible,
        candidate_budget=1,
        maximum_action_size=4,
        stopping_rule="marginal_utility",
        utility_threshold=3.0,
        conflict_normalization="none",
        position_temperature=0.0,
    )
    safe_pair = generate_stopped_soft_full_candidates(
        dependency,
        entropy,
        confidence,
        eligible,
        candidate_budget=1,
        maximum_action_size=4,
        stopping_rule="marginal_utility",
        utility_threshold=0.0,
        conflict_normalization="none",
        position_temperature=0.0,
    )

    assert singleton.selected_positions[0, 0].tolist() == [0, -1, -1, -1]
    assert singleton.action_sizes[0, 0].item() == 1
    assert safe_pair.selected_positions[0, 0].tolist() == [0, 2, -1, -1]
    assert safe_pair.action_sizes[0, 0].item() == 2
    assert safe_pair.metadata[0]["stopping_reason_by_batch"] == (
        "marginal_utility_threshold",
    )


def test_entropy_budget_stops_before_an_uncertain_addition():
    dependency = torch.zeros((1, 3, 3), dtype=torch.float32)
    entropy = torch.tensor([[0.2, 0.3, 0.8]])
    confidence = torch.full((1, 3), 0.5)
    eligible = torch.ones((1, 3), dtype=torch.bool)

    candidates = generate_stopped_soft_full_candidates(
        dependency,
        entropy,
        confidence,
        eligible,
        candidate_budget=1,
        maximum_action_size=3,
        stopping_rule="entropy_budget",
        entropy_budget=0.6,
        position_temperature=0.0,
    )

    assert candidates.selected_positions[0, 0].tolist() == [0, 1, -1]
    assert candidates.action_sizes[0, 0].item() == 2
    assert candidates.metadata[0]["stopping_reason_by_batch"] == (
        "entropy_budget",
    )


@pytest.mark.parametrize(
    ("strategy", "weight", "seed", "positions"),
    (
        ("legacy", 0.0, 0, [0, 2]),
        ("incoming", 0.0, 1, [1]),
        ("incoming", 1.0, 3, [0, 3]),
        ("confidence", 0.0, 0, [0, 2]),
    ),
)
def test_entropy_budget_corrected_seed_changes_start_and_retains_stopping(
    strategy, weight, seed, positions,
):
    # Incoming scores are .6 * (4 + 3) = 4.2 at position 1 and
    # .8 * .5 * 3 = 1.2 at position 3. Own-entropy weighting reverses them:
    # 4.2 * exp(-3) < 1.2 * exp(-.1). Outgoing utility still prefers 0, then 2.
    candidates = generate_stopped_soft_full_candidates(
        *_asymmetric_seed_case(),
        candidate_budget=1,
        maximum_action_size=5,
        stopping_rule="entropy_budget",
        entropy_budget=2.0,
        confidence_exponent=0.0,
        conflict_penalty=0.0,
        position_temperature=0.0,
        seed_strategy=strategy,
        seed_entropy_weight=weight,
    )

    assert candidates.seed_anchors[0, 0].item() == seed
    assert candidates.selected_positions[0, 0].tolist() == (
        positions + [-1] * (5 - len(positions))
    )
    assert candidates.action_sizes[0, 0].item() == len(positions)
    assert candidates.metadata[0]["stopping_reason_by_batch"] == (
        "entropy_budget",
    )
    # A seed may itself exceed the budget; the decoder must still make progress.
    entropy = _asymmetric_seed_case()[1]
    assert len(positions) == 1 or entropy[0, positions].sum().item() <= 2.0
    assert candidates.configuration["seed_strategy"] == strategy
    assert candidates.configuration["seed_entropy_weight"] == weight


def test_incoming_seed_uses_confidence_with_legacy_exponent_zero():
    dependency, entropy, confidence, eligible = _asymmetric_seed_case()
    confidence[0, 1] = 0.1
    candidates = generate_stopped_soft_full_candidates(
        dependency, entropy, confidence, eligible,
        candidate_budget=1,
        maximum_action_size=5,
        stopping_rule="entropy_budget",
        entropy_budget=0.0,
        confidence_exponent=0.0,
        position_temperature=0.0,
        seed_strategy="incoming",
    )

    # Position 1 now scores .1 * 7 = .7, below position 3's 1.2.
    assert candidates.seed_anchors[0, 0].item() == 3


@pytest.mark.parametrize("strategy,weight", (("incoming", 0.0), ("incoming", 1.0), ("confidence", 0.0)))
def test_corrected_seeds_ignore_ineligible_queries_and_keys(strategy, weight):
    dependency, entropy, confidence, eligible = _asymmetric_seed_case()
    eligible[0, 4] = False
    # These edges would otherwise make 2 or the excluded position 4 win.
    dependency[0, 4, 2] = 10000.0
    dependency[0, 2, 4] = 10000.0
    confidence[0, 4] = 1.0
    expected_seed = 0 if strategy == "confidence" else (3 if weight else 1)
    # Include an empty batch row to exercise invalid padding alongside valid seeds.
    candidates = generate_stopped_soft_full_candidates(
        dependency.repeat(2, 1, 1),
        entropy.repeat(2, 1),
        confidence.repeat(2, 1),
        torch.cat((eligible, torch.zeros_like(eligible))),
        candidate_budget=4,
        maximum_action_size=5,
        stopping_rule="entropy_budget",
        entropy_budget=0.0,
        position_temperature=0.0,
        seed_strategy=strategy,
        seed_entropy_weight=weight,
    )

    assert candidates.seed_anchors[0, 0].item() == expected_seed
    assert sorted(candidates.seed_anchors[:, 0].tolist()) == [0, 1, 2, 3]
    assert not candidates.candidate_masks[:, :, 4].any()
    assert not candidates.candidate_valid[:, 1].any()
    assert candidates.seed_anchors[:, 1].tolist() == [-1] * 4


@pytest.mark.parametrize("weight,seed", ((0.0, 1), (1.0, 3)))
def test_committed_anchor_support_changes_companions_but_not_corrected_seed(
    weight, seed,
):
    dependency, entropy, confidence, eligible = _asymmetric_seed_case()
    eligible[0, 4] = False
    confidence[0, 4] = 0.95
    dependency[0, 2, 4] = 1000.0
    empty = initialize_committed_anchor_state(eligible, confidence_threshold=0.9)
    anchored = record_committed_anchors(
        empty, ~eligible, confidence, torch.arange(5).unsqueeze(0), commit_step=0,
    )
    arguments = dict(
        candidate_budget=1,
        maximum_action_size=5,
        stopping_rule="entropy_budget",
        entropy_budget=4.1,
        conflict_penalty=0.0,
        position_temperature=0.0,
    )

    unanchored = generate_stopped_soft_full_candidates(
        dependency, entropy, confidence, eligible,
        **arguments, anchor_state=empty,
        seed_strategy="incoming", seed_entropy_weight=weight,
    )
    supported = generate_stopped_soft_full_candidates(
        dependency, entropy, confidence, eligible,
        **arguments, anchor_state=anchored,
        seed_strategy="incoming", seed_entropy_weight=weight,
    )

    assert unanchored.seed_anchors[0, 0].item() == seed
    assert supported.seed_anchors[0, 0].item() == seed
    assert unanchored.metadata[0]["construction_order_by_batch"][0][:2] == (seed, 0)
    assert supported.metadata[0]["construction_order_by_batch"][0][:2] == (seed, 2)
    assert not supported.candidate_masks[:, :, 4].any()
    legacy = generate_stopped_soft_full_candidates(
        dependency, entropy, confidence, eligible,
        **arguments, anchor_state=anchored,
    )
    # The same support is strong enough to dominate the legacy seed utility.
    assert legacy.seed_anchors[0, 0].item() == 2


@pytest.mark.parametrize("entropy_budget", (2.0, 100.0))
def test_seed_policy_preserves_companions_and_singleton_refill_for_same_order(
    monkeypatch, entropy_budget,
):
    monkeypatch.setattr(
        adaptive_cardinality, "_seed_order", lambda *args, **kwargs: list(range(5)),
    )
    pools = [
        generate_stopped_soft_full_candidates(
            *_asymmetric_seed_case(),
            candidate_budget=5,
            maximum_action_size=5,
            stopping_rule="entropy_budget",
            entropy_budget=entropy_budget,
            conflict_penalty=0.7,
            seed_strategy=strategy,
            seed_entropy_weight=weight,
        )
        for strategy, weight in (
            ("legacy", 0.0), ("incoming", 0.0), ("incoming", 1.0), ("confidence", 0.0),
        )
    ]

    original = pools[0]
    assert any(
        record["fallback_source_by_batch"] == ("adaptive_singleton_refill",)
        for record in original.metadata
    )
    for pool in pools[1:]:
        assert torch.equal(pool.candidate_masks, original.candidate_masks)
        assert torch.equal(pool.seed_anchors, original.seed_anchors)
        assert torch.equal(pool.proposal_scores, original.proposal_scores)
        assert pool.metadata == original.metadata
        assert pool.configuration["refill_ranking"] == "legacy_companion_utility"
    if entropy_budget == 100.0:
        assert original.action_sizes[:, 0].tolist() == [5, 1, 1, 1, 1]
        assert original.seed_anchors[1:, 0].tolist() == [0, 2, 1, 3]


def test_adaptive_legacy_seed_default_preserves_candidates_and_rng_state():
    arguments = dict(
        candidate_budget=5,
        maximum_action_size=5,
        stopping_rule="entropy_budget",
        entropy_budget=2.0,
        position_temperature=0.7,
        generation_seed=42,
    )
    rng_before = torch.random.get_rng_state().clone()
    default = generate_stopped_soft_full_candidates(
        *_asymmetric_seed_case(), **arguments,
    )
    explicit = generate_stopped_soft_full_candidates(
        *_asymmetric_seed_case(), **arguments,
        seed_strategy="legacy", seed_entropy_weight=0.0,
    )

    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert torch.equal(default.candidate_masks, explicit.candidate_masks)
    assert torch.equal(default.seed_anchors, explicit.seed_anchors)
    assert torch.equal(default.proposal_scores, explicit.proposal_scores)
    assert default.metadata == explicit.metadata


@pytest.mark.parametrize(
    ("strategy", "weight", "error"),
    (
        ("unknown", 0.0, ValueError),
        ("legacy", 1.0, ValueError),
        ("confidence", 1.0, ValueError),
        ("incoming", -1.0, ValueError),
        ("incoming", float("nan"), ValueError),
        ("incoming", float("inf"), ValueError),
        ("incoming", True, TypeError),
        ("incoming", "1.0", TypeError),
    ),
)
def test_adaptive_generator_rejects_invalid_seed_settings(strategy, weight, error):
    with pytest.raises(error):
        generate_stopped_soft_full_candidates(
            *_asymmetric_seed_case(),
            candidate_budget=1,
            maximum_action_size=5,
            stopping_rule="entropy_budget",
            seed_strategy=strategy,
            seed_entropy_weight=weight,
        )


@pytest.mark.parametrize(
    ("stopping_rule", "utility_threshold", "entropy_budget"),
    (("marginal_utility", 0.1, 10.0), ("entropy_budget", 0.0, 0.8)),
)
def test_vectorized_stopped_subset_matches_scalar_reference(
    stopping_rule,
    utility_threshold,
    entropy_budget,
):
    torch.manual_seed(19)
    utility = torch.rand(9)
    entropy = torch.rand(9) * 0.3
    confidence = torch.rand(9)
    conflict = torch.rand((9, 9))
    conflict = 0.5 * (conflict + conflict.T)
    conflict.fill_diagonal_(0)
    arguments = {
        "seed": 3,
        "eligible_positions": [0, 1, 3, 4, 6, 7, 8],
        "maximum_action_size": 6,
        "utility": utility,
        "entropy": entropy,
        "confidence": confidence,
        "conflict": conflict,
        "conflict_penalty": 0.7,
        "stopping_rule": stopping_rule,
        "utility_threshold": utility_threshold,
        "entropy_budget": entropy_budget,
    }

    expected_selected, expected_marginals, expected_reason = (
        _scalar_stopped_subset_reference(**arguments)
    )
    selected, marginals, reason = _construct_stopped_soft_full_subset(**arguments)

    assert selected == expected_selected
    assert marginals == pytest.approx(expected_marginals)
    assert reason == expected_reason


@pytest.mark.parametrize("entropy_scale", (0.0, 0.01, 0.05, 0.3, 3.0))
@pytest.mark.parametrize("position_count", (16, 64, 200))
def test_early_growth_exit_never_changes_the_entropy_budget_result(
    monkeypatch, entropy_scale, position_count,
):
    generator = torch.Generator().manual_seed(position_count)
    conflict = torch.rand((position_count, position_count), generator=generator)
    arguments = {
        "eligible_positions": list(range(position_count)),
        "maximum_action_size": position_count,
        "utility": torch.rand(position_count, generator=generator),
        "entropy": torch.rand(position_count, generator=generator) * entropy_scale,
        "confidence": torch.rand(position_count, generator=generator),
        "conflict": 0.5 * (conflict + conflict.T),
        "conflict_penalty": 1.0,
        "stopping_rule": "entropy_budget",
        "utility_threshold": 0.0,
        "entropy_budget": 2.0,
    }
    for seed in (0, position_count // 2, position_count - 1):
        results = []
        for interval in (position_count + 1, 32, 2):
            monkeypatch.setattr(
                adaptive_cardinality, "_GROWTH_CHECK_INTERVAL", interval,
            )
            results.append(
                _construct_stopped_soft_full_subset(seed=seed, **arguments)
            )
        assert results[1] == results[0]
        assert results[2] == results[0]


def test_full_set_candidate_avoids_rebuilding_duplicate_for_every_seed(monkeypatch):
    dependency = torch.zeros((1, 64, 64), dtype=torch.float32)
    entropy = torch.zeros((1, 64), dtype=torch.float32)
    confidence = torch.full((1, 64), 0.9)
    eligible = torch.ones((1, 64), dtype=torch.bool)
    original = adaptive_cardinality._construct_stopped_soft_full_subset
    calls = []

    def counted_construct(**kwargs):
        calls.append(kwargs["seed"])
        return original(**kwargs)

    monkeypatch.setattr(
        adaptive_cardinality,
        "_construct_stopped_soft_full_subset",
        counted_construct,
    )
    candidates = generate_stopped_soft_full_candidates(
        dependency,
        entropy,
        confidence,
        eligible,
        candidate_budget=4,
        maximum_action_size=64,
        stopping_rule="entropy_budget",
        entropy_budget=2.0,
        generation_seed=42,
    )

    assert len(calls) == 1
    assert candidates.action_sizes[:, 0].tolist() == [64, 1, 1, 1]
    assert candidates.configuration["seed_attempt_count_by_batch"] == (1,)
    assert candidates.configuration["full_set_short_circuit_by_batch"] == (True,)


def test_joint_pool_includes_size_identity_and_clips_when_masks_are_fewer():
    dependency = torch.zeros((1, 4, 4), dtype=torch.float32)
    entropy = torch.ones((1, 4), dtype=torch.float32)
    confidence = torch.full((1, 4), 0.5)
    all_eligible = torch.ones((1, 4), dtype=torch.bool)

    complete = generate_joint_k_dependency_candidates(
        dependency,
        entropy,
        confidence,
        all_eligible,
        action_sizes="1|2|4",
        candidate_budget_per_size=1,
        position_temperature=0.0,
    )
    assert complete.action_sizes[:, 0].tolist() == [1, 2, 4]
    assert [row["requested_action_size"] for row in complete.metadata] == [1, 2, 4]

    two_eligible = torch.tensor([[True, True, False, False]])
    clipped = generate_joint_k_dependency_candidates(
        dependency,
        entropy,
        confidence,
        two_eligible,
        action_sizes="1|2|4",
        candidate_budget_per_size=1,
        position_temperature=0.0,
    )
    assert clipped.action_sizes[:, 0].tolist() == [1, 2, 0]
    assert clipped.candidate_valid[:, 0].tolist() == [True, True, False]


def test_size_aware_rules_can_choose_k1_or_safe_k2():
    candidates = _variable_size_candidate_batch()
    uncertain_second = torch.tensor([[0.1, 5.0]])
    raw_prefers_k2 = _lookahead(candidates, (4.0, 6.0))

    immediate_cost = apply_size_aware_scoring(
        raw_prefers_k2,
        candidates,
        uncertain_second,
        rule="immediate_cost",
        immediate_cost_weight=1.0,
    )
    per_token = apply_size_aware_scoring(
        raw_prefers_k2,
        candidates,
        uncertain_second,
        rule="per_token",
    )
    assert immediate_cost.lookahead.best_index.item() == 0
    assert per_token.lookahead.best_index.item() == 0
    assert torch.equal(immediate_cost.raw_scores, raw_prefers_k2.scores)

    safe_k2_gain = _lookahead(candidates, (3.0, 7.0))
    safe_pair = apply_size_aware_scoring(
        safe_k2_gain,
        candidates,
        torch.tensor([[0.1, 0.1]]),
        rule="per_token",
    )
    assert safe_pair.lookahead.best_index.item() == 1
    assert safe_pair.lookahead.best_mask.sum().item() == 2
