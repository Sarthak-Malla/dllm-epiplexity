"""Run python -m pytest scripts/tests/test_ctca_span_fusion.py for Stage 04."""

import itertools
import math
from dataclasses import replace

import pytest
import torch

from dllm.pipelines.tse.ctca.alignment import ScoredEdge, align_regions, solve_alignment
from dllm.pipelines.tse.ctca.candidates import SpanEdge, TextMatch, TokenSpan, discover_candidates
from dllm.pipelines.tse.ctca.native import MaskRegion, SpanSearchConfig
from dllm.pipelines.tse.ctca.span_fusion import fuse_spans, project_edge
from test_ctca_candidates import native, tokenizer


def fixture(master, auxiliary, groups, dtype=torch.float64):
    master = torch.tensor(master, dtype=dtype)
    auxiliary = torch.tensor(auxiliary, dtype=dtype)

    def spans(rows, tuples):
        return tuple(TokenSpan(ids, sum(math.log(float(rows[j, token])) for j, token in enumerate(ids)))
                     for ids in tuples)

    matches = tuple(
        TextMatch(str(index).encode(), spans(master, left), spans(auxiliary, right))
        for index, (left, right) in enumerate(groups)
    )
    edge = SpanEdge(0, 0, len(master), len(auxiliary), matches)
    return master, auxiliary, edge


def fuse(master, auxiliary, edge, weight=.5, *, coverage_weighted=True):
    # Production packs equal region sizes, with extra slots on the shorter side as gaps.
    size = max(len(master), len(auxiliary))

    def pad(rows):
        return torch.cat((rows, rows[:1].expand(size - len(rows), -1)))

    rows = native(pad(master), pad(auxiliary), SpanSearchConfig())
    alignment = solve_alignment(size, size, (ScoredEdge(edge, 1),), band=None)
    fused, (diagnostic,) = fuse_spans(
        rows, ((rows.regions[0], alignment),), weight, coverage_weighted=coverage_weighted,
    )
    torch.testing.assert_close(fused[len(master):], rows.master[len(master):].to(fused))
    return fused[:len(master)], diagnostic


def joint_reference(master, auxiliary, edge, weight):
    """Enumerate both Cartesian supports using direct float64 products."""
    def joint(rows):
        return {
            ids: math.prod(float(rows[j, token]) for j, token in enumerate(ids))
            for ids in itertools.product(range(rows.shape[1]), repeat=len(rows))
        }

    master_joint, auxiliary_joint = joint(master), joint(auxiliary)
    assert math.fsum(master_joint.values()) == pytest.approx(1)
    assert math.fsum(auxiliary_joint.values()) == pytest.approx(1)
    pairs = [(set(x.ids for x in group.master), set(x.ids for x in group.auxiliary))
             for group in edge.matches]
    zm = sum(master_joint[ids] for ids in set.union(*(left for left, _ in pairs)))
    za = sum(auxiliary_joint[ids] for ids in set.union(*(right for _, right in pairs)))
    projected = {}
    for left, right in pairs:
        left_total = sum(master_joint[ids] for ids in left)
        right_total = sum(auxiliary_joint[ids] for ids in right)
        for ids in left:
            projected[ids] = right_total * master_joint[ids] / (za * left_total)
    mix = weight * min(zm, za)
    joint_result = {ids: (1 - mix) * mass + mix * projected.get(ids, 0)
                    for ids, mass in master_joint.items()}
    marginals = torch.zeros_like(master, dtype=torch.float64)
    for ids, mass in joint_result.items():
        for j, token in enumerate(ids):
            marginals[j, token] += mass
    return projected, joint_result, marginals


@pytest.mark.parametrize("master,auxiliary,groups,weight,expected", [
    ([[.65, .25, .10]], [[.80, .15, .05], [.90, .06, .04]],
     [([(i,)], [(i, 0)]) for i in range(3)], .45, [[.7175, .205, .0775]]),
    ([[.80, .20], [.90, .10]], [[.65, .25, .10]],
     [([(0, 0)], [(0,)]), ([(1, 0)], [(1,)]), ([(0, 1)], [(2,)])],
     .49, [[.7755, .2245], [.90, .10]]),
    ([[.80, .20], [.90, .10]], [[.85, .15], [.95, .05]],
     [([(0, 0)], [(0, 0)])], .36, [[.872, .128], [.936, .064]]),
    ([[.60, .40], [.60, .40]], [[.90, .10]],
     [([(0, 0)], [(0,)]), ([(1, 1)], [(1,)])], .26, [[.678, .322], [.678, .322]]),
    ([[.01, .99]], [[.90, .10]], [([(0,)], [(0,)])], .005, [[.01495, .98505]]),
])
def test_documented_examples(master, auxiliary, groups, weight, expected):
    master, auxiliary, edge = fixture(master, auxiliary, groups)
    projected, joint, oracle = joint_reference(master, auxiliary, edge, .5)
    projection = project_edge(edge, master, auxiliary)
    assert projection.auxiliary_on_master == pytest.approx(projected, abs=1e-10)
    actual, diagnostic = fuse(master, auxiliary, edge)
    assert diagnostic.auxiliary_weight == pytest.approx(weight)
    torch.testing.assert_close(actual, oracle, rtol=0, atol=1e-10)
    torch.testing.assert_close(actual, torch.tensor(expected, dtype=actual.dtype), rtol=0, atol=1e-10)
    if weight == .49:
        assert list(sorted(joint.values())) == pytest.approx([.0102, .0898, .2143, .6857])
    if weight == .36:
        assert joint[(0, 0)] == pytest.approx(.8208)


def test_alias_mass_deduplication_and_order():
    master, auxiliary, edge = fixture(
        [[.20, .10, .30, .40]], [[.20, .30, .10, .40]],
        [([(0,), (1,)], [(0,), (1,)]), ([(2,)], [(2,)])],
    )
    group, other = edge.matches
    duplicate = replace(edge, matches=(other, group, group, replace(
        group, master=group.master[::-1], auxiliary=group.auxiliary[::-1]
    )))
    projection = project_edge(duplicate, master, auxiliary)
    assert projection.master_coverage == pytest.approx(.60)
    assert projection.auxiliary_coverage == pytest.approx(.60)
    assert projection.auxiliary_on_master == pytest.approx({(0,): 5/9, (1,): 5/18, (2,): 1/6})
    assert projection.auxiliary_on_master == project_edge(edge, master, auxiliary).auxiliary_on_master
    assert project_edge(replace(edge, matches=(group,)), master, auxiliary).master_coverage == pytest.approx(.30)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16, torch.float16])
def test_randomized_oracle_and_mixed_precision(dtype):
    rng = torch.Generator().manual_seed(415)
    max_error = 0.0
    for _ in range(32):
        # Binary fractions make native rows exactly normalized in every tested dtype.
        totals = torch.randint(1, 32, (4,), generator=rng).tolist()
        master, auxiliary, edge = fixture(
            [[x/32, (32-x)/32] for x in totals[:2]],
            [[x/32, (32-x)/32] for x in totals[2:]],
            [([(0,0), (1,1)], [(0,0)]), ([(0,1)], [(1,0), (1,1)])], dtype,
        )
        actual, diag = fuse(master, auxiliary, edge)
        _, _, oracle = joint_reference(master, auxiliary, edge, .5)
        max_error = max(max_error, float((actual - oracle).abs().max()))
        assert 0 <= diag.master_coverage <= 1 and 0 <= diag.auxiliary_coverage <= 1
        assert actual.dtype == torch.promote_types(master.dtype, torch.float32)
        assert (actual >= 0).all()
        torch.testing.assert_close(actual.sum(1), torch.ones(2, dtype=actual.dtype), atol=1e-6, rtol=0)
        variation = (actual - master).abs().sum(dim=1) / 2
        assert (variation <= diag.auxiliary_weight + 1e-6).all()
    assert max_error < (1e-10 if dtype == torch.float64 else 1e-6)
    print(f"{dtype}: max marginal error {max_error:.3g}")


def test_fixed_weight_endpoints_and_joint_coherence():
    master, auxiliary, edge = fixture(
        [[.40, .35, .25], [.50, .50, 0]], [[.40, .35, .25]],
        [([(0,0)], [(0,)]), ([(1,1)], [(1,)]), ([(2,1)], [(2,)])],
    )
    torch.testing.assert_close(fuse(master, auxiliary, edge, 0)[0], master, rtol=0, atol=0)
    actual, diagnostic = fuse(master, auxiliary, edge, 1, coverage_weighted=False)
    assert diagnostic.auxiliary_weight == 1
    torch.testing.assert_close(actual, torch.tensor([[.40,.35,.25], [.40,.60,0]], dtype=actual.dtype))
    assert tuple(actual.argmax(dim=1).tolist()) not in project_edge(edge, master, auxiliary).auxiliary_on_master
    rows, aux, identical = fixture([[.25,.75]], [[.25,.75]], [([(0,)], [(0,)]), ([(1,)], [(1,)])])
    for weight in (0, .5, 1):
        torch.testing.assert_close(fuse(rows, aux, identical, weight)[0], rows)


@pytest.mark.parametrize("log_mass,reason", [
    (-math.inf, "zero_support"), (math.nan, "invalid_log_mass"),
    (math.inf, "invalid_log_mass"), (.01, "invalid_log_mass"),
    (-1000, "coverage_underflow"),
])
@pytest.mark.parametrize("side", ["master", "auxiliary"])
def test_invalid_mass_abstains(log_mass, reason, side):
    master, auxiliary, edge = fixture([[.5,.5]], [[.5,.5]], [([(0,)], [(0,)])])
    group, = edge.matches
    invalid = replace(group, **{side: (TokenSpan((0,), log_mass),)})
    actual, diag = fuse(master, auxiliary, replace(edge, matches=(invalid,)))
    assert diag.reason == reason and diag.auxiliary_weight == 0
    assert torch.equal(actual, master)


def test_unsupported_and_overmass_evidence_abstains():
    master, auxiliary, edge = fixture([[.5,.5,0]], [[.5,.5]], [([(0,)], [(0,)])])
    group, = edge.matches
    for groups, reason in [
        ((), "no_matches"),
        ((replace(group, master=(TokenSpan((2,), -1),)),), "invalid_native_support"),
        ((replace(group, master=(TokenSpan((4,), -1),)),), "invalid_tuple"),
        ((replace(group, master=(TokenSpan((0,), 0), TokenSpan((1,), 0))),), "invalid_coverage"),
        ((group, replace(group, text=b"second")), "conflicting_tuple"),
    ]:
        actual, diag = fuse(master, auxiliary, replace(edge, matches=groups))
        assert diag.reason == reason and torch.equal(actual, master)


def test_underflow_uses_log_domain_and_preserves_master():
    master, auxiliary, edge = fixture(
        [[1e-30, 1]] * 3, [[1e-30, 1]] * 3, [([(0,0,0)], [(0,0,0)])], torch.float32,
    )
    result = project_edge(edge, master, auxiliary)
    assert result.master_coverage == pytest.approx(1e-90, rel=1e-6, abs=0)
    assert result.auxiliary_on_master == {(0,0,0): 1.0}
    actual, diag = fuse(master, auxiliary, edge)
    assert diag.reason == "weight_underflow" and torch.equal(actual, master)


def test_packed_rows_are_isolated_and_cannot_be_reused():
    master, auxiliary, edge = fixture([[.25,.75]], [[.90,.10]], [([(0,)], [(0,)])])
    first, second = MaskRegion(0, 2, 3, slice(0, 2)), MaskRegion(1, 0, 0, slice(2, 4))
    rows = native(master.repeat(4, 1), auxiliary.repeat(4, 1), SpanSearchConfig(), (first, second))
    shifted = replace(edge, master_start=1)
    alignment = solve_alignment(2, 2, (ScoredEdge(shifted, 1),), band=None)
    actual, diagnostics = fuse_spans(rows, ((second, alignment),), .5)
    assert diagnostics[0].region == second
    assert torch.equal(actual[:3], rows.master[:3])
    assert actual[3, 0] == pytest.approx(.34375)
    assert torch.equal(rows.master, master.repeat(4, 1))
    unchanged, diagnostics = fuse_spans(
        replace(rows, invalid_auxiliary_rows=(2,)), ((second, alignment),), .5
    )
    assert diagnostics[0].reason == "invalid_auxiliary_rows"
    assert torch.equal(unchanged, rows.master)
    with pytest.raises(ValueError, match="reuse"):
        fuse_spans(rows, ((second, alignment), (second, alignment)), .5)


def test_discovery_alignment_and_fusion_share_region_coordinates():
    master = tokenizer([" am", " playing", " outside", " walking"])
    auxiliary = tokenizer([" am", " play", "ing"])
    config = SpanSearchConfig(max_length=2)
    rows = native(
        torch.tensor([[1., 0, 0, 0], [0, .8, 0, .2], [0, 0, 1, 0]]),
        torch.eye(3),
        config,
    )
    alignments = align_regions(discover_candidates(rows, master, auxiliary, config), config)
    actual, diagnostics = fuse_spans(rows, alignments, .5)
    assert [item.auxiliary_weight for item in diagnostics] == pytest.approx([.5, .4])
    torch.testing.assert_close(actual[1], torch.tensor([0., .88, 0, .12]))
    assert torch.equal(actual[2], rows.master[2])
