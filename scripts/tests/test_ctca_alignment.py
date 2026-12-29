"""Run python -m pytest scripts/tests/test_ctca_alignment.py for Stage 03."""

import math
import random
from dataclasses import replace

import pytest

from dllm.pipelines.tse.ctca.alignment import (
    ScoredEdge, align_regions, score_edge, solve_alignment, solve_same_start_greedy,
)
from dllm.pipelines.tse.ctca.candidates import RegionCandidates, SpanEdge, TextMatch, TokenSpan
from dllm.pipelines.tse.ctca.native import MaskRegion, SpanSearchConfig
from test_ctca_candidates import find, tokenizer


def edge(j, i, r=1, s=1, p=1.0, q=1.0):
    master = TokenSpan(tuple(range(r)), math.log(p))
    auxiliary = TokenSpan(tuple(range(s)), math.log(q))
    return SpanEdge(j, i, r, s, (TextMatch(b"text", (master,), (auxiliary,)),))


def align(size, *edges, config=SpanSearchConfig(), greedy=False):
    region = MaskRegion(0, 0, 0, slice(0, size))
    return align_regions((RegionCandidates(region, edges, 0),), config, greedy=greedy)[0][1]


def path(alignment):
    return [(0, 0), *(step.end for step in alignment.steps)]


@pytest.mark.parametrize("reverse", [False, True])
def test_original_example(reverse):
    am = edge(0, 0, p=.90, q=.95)
    playing = edge(1, 1, r=1, s=2, p=.65, q=.72)
    if reverse:
        playing = edge(1, 1, r=2, s=1, p=.72, q=.65)
    result = align(3, am, playing)
    middle = (3, 2) if reverse else (2, 3)
    assert path(result) == [(0, 0), (1, 1), middle, (3, 3)]
    assert result.matches == (am, playing)
    assert result.score == pytest.approx(2 * (math.sqrt(.90 * .95) - .5)
                                         + 3 * (math.sqrt(.65 * math.sqrt(.72)) - .5))


def test_identity_and_many_to_many():
    assert path(align(3, *(edge(j, j) for j in range(3)))) == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert path(align(3, edge(0, 0, 2, 3))) == [(0, 0), (2, 3), (3, 3)]


def test_shift_with_real_discovery_and_stage_recalculation():
    a = tokenizer([" am", " playing", " today", " outside"])
    b = tokenizer([" am", " play", "ing", " today"])
    scores = [[float(i == j) for i in range(4)] for j in range(4)]
    config = SpanSearchConfig(max_length=2)
    candidates = find(a, b, scores, scores, config)
    result = align_regions(candidates, config)[0][1]
    assert any(e.master_start == 2 and e.auxiliary_start == 3
               and any(group.text == b" today" for group in e.matches)
               for e in result.matches)
    # The interior anchor now separates the remaining slots.
    regions = (MaskRegion(0, 0, 0, slice(0, 1)), MaskRegion(0, 2, 3, slice(1, 3)))
    updated_today = [0, 0, .2, .8]
    next_rows = find(a, b, [scores[0], scores[2], scores[3]],
                     [scores[0], updated_today, scores[2]], config, regions=regions)
    actual = align_regions(next_rows, config)
    assert tuple(region for region, _ in actual) == regions
    assert [match.master_start for match in actual[1][1].matches] == [0]
    assert actual[1][1].matches[0].matches[0].text == b" today"
    assert actual[1][1].matches[0].matches[0].auxiliary[0].log_probability == pytest.approx(math.log(.8))


@pytest.mark.parametrize("first,second", [
    (edge(0, 1), edge(1, 0)), (edge(1, 1, 1, 2), edge(2, 2)),
])
def test_crossing_and_overlapping_matches(first, second):
    assert len(align(3, first, second).matches) == 1


def test_global_vs_greedy():
    whole, left, right = edge(0, 0, 2, 2), edge(0, 0), edge(1, 1)
    edges = (ScoredEdge(whole, 3), ScoredEdge(left, 2), ScoredEdge(right, 2))
    optimal = solve_alignment(2, 2, edges, band=2)
    greedy = solve_same_start_greedy(2, 2, edges)
    assert optimal.matches == (left, right)
    assert optimal.score == 4
    assert greedy.matches == (whole,)
    assert greedy.score == 3
    assert solve_same_start_greedy(2, 2, (ScoredEdge(edge(0, 1), 10),)).matches == ()


def test_threshold_and_zero_reward_ties():
    low = edge(0, 0, p=.25, q=.25)
    equal = edge(0, 0, p=.5, q=.5)
    assert score_edge(low, SpanSearchConfig()) is None
    assert score_edge(equal, SpanSearchConfig()).reward == 0
    empty = align(1)
    assert empty.score == 0 and len(empty.steps) == 2
    tied = align(1, low, equal)
    assert tied.matches == () and tied.ambiguous
    assert tied.fallback_reason is None
    weighted = align(1, equal, config=SpanSearchConfig(master_gap=.1))
    assert weighted.matches == (equal,) and not weighted.ambiguous


def test_reward_uses_best_shared_text_and_retains_raw_mass():
    candidate = edge(1, 2, 1, 2, .65, .72)
    other = TextMatch(b"other", (TokenSpan((0,), math.log(.99)),),
                      (TokenSpan((0, 1), math.log(.01)),))
    candidate = replace(candidate, matches=(*candidate.matches, other))
    config = SpanSearchConfig(shift_penalty=.1)
    scored = score_edge(candidate, config)
    assert scored.reward == pytest.approx(3 * (math.sqrt(.65 * math.sqrt(.72)) - .5) - .1)
    assert scored.edge is candidate
    assert math.exp(scored.edge.matches[0].auxiliary[0].log_probability) == pytest.approx(.72)


def test_repeated_text_tie_is_deterministic():
    edges = (edge(0, 1), edge(1, 0))
    result = align(2, *edges)
    assert result.ambiguous and len(result.matches) == 1
    assert result == align(2, *reversed(edges))


def test_band_and_unreachable_fallback():
    shifted = ScoredEdge(edge(0, 2), 5)
    assert solve_alignment(3, 3, (shifted,), band=2).matches == (shifted.edge,)
    assert solve_alignment(3, 3, (shifted,), band=1).matches == ()
    assert solve_alignment(3, 3, (shifted,), band=None).matches == (shifted.edge,)
    result = solve_alignment(1, 3, (shifted,), band=1, master_gap=.5, auxiliary_gap=.25)
    assert result.matches == () and path(result)[-1] == (1, 3)
    assert result.fallback_reason == "band_unreachable"
    assert result.score == -1.25


def test_invalid_transitions_and_gap_costs():
    invalid = [edge(-1, 0), edge(0, -1), edge(0, 0, 0, 1), edge(0, 0, 4, 1)]
    chosen = ScoredEdge(edge(1, 0), 2)
    items = tuple(ScoredEdge(item, 99) for item in invalid) + (chosen,)
    result = solve_alignment(2, 2, items, band=1, master_gap=.25, auxiliary_gap=.5)
    assert path(result) == [(0, 0), (1, 0), (2, 1), (2, 2)]
    assert result.score == 1.25


def enumerate_scores(n, h, edges, band, master_gap, auxiliary_gap, point=(0, 0)):
    if point == (n, h):
        yield 0
        return
    j, i = point
    options = [(item.end, item.reward) for item in edges if item.start == point]
    options += [((j + 1, i), -master_gap), ((j, i + 1), -auxiliary_gap)]
    for (end_j, end_i), reward in options:
        if end_j <= n and end_i <= h and (band is None or abs(end_j - end_i) <= band):
            for tail in enumerate_scores(n, h, edges, band, master_gap, auxiliary_gap, (end_j, end_i)):
                yield reward + tail


def test_randomized_exhaustive_oracle():
    rng = random.Random(23)
    for n in range(1, 5):
        for h in range(1, 5):
            for band in (None, 0, 1, 2):
                edges = tuple(
                    ScoredEdge(edge(j, i, r, s), rng.randrange(-3, 5) / 4)
                    for j in range(n) for i in range(h)
                    for r in range(1, min(3, n - j) + 1)
                    for s in range(1, min(3, h - i) + 1)
                    if rng.random() < .5
                )
                oracle = list(enumerate_scores(n, h, edges, band, .25, .5))
                answer = solve_alignment(n, h, edges, band=band, master_gap=.25, auxiliary_gap=.5)
                assert path(answer)[-1] == (n, h)
                cursor = (0, 0)
                score = 0
                for step in answer.steps:
                    assert step.start == cursor
                    if step.match is not None:
                        assert step.match in edges
                        assert step.start == step.match.start and step.end == step.match.end
                        score += step.match.reward
                    else:
                        delta = tuple(b - a for a, b in zip(step.start, step.end))
                        assert delta in ((1, 0), (0, 1))
                        score -= .25 if delta == (1, 0) else .5
                    cursor = step.end
                assert answer.score == score
                if oracle:
                    assert answer.score == max(oracle)
                    assert answer.ambiguous == (oracle.count(max(oracle)) > 1)
                else:
                    assert answer.fallback_reason == "band_unreachable"
                    assert not answer.matches
