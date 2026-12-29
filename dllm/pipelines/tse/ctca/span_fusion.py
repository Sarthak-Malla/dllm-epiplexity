"""Fuse aligned SA-CTCA spans. Test with python -m pytest scripts/tests/test_ctca_span_fusion.py."""

import math
from collections import defaultdict
from dataclasses import dataclass

import torch

from .alignment import Alignment
from .candidates import SpanEdge
from .native import MaskRegion, NativeRows


@dataclass(frozen=True)
class SpanProjection:
    master_coverage: float
    auxiliary_coverage: float
    auxiliary_on_master: dict[tuple[int, ...], float]
    reason: str | None = None


@dataclass(frozen=True)
class EdgeFusion:
    region: MaskRegion
    edge: SpanEdge
    master_coverage: float
    auxiliary_coverage: float
    auxiliary_weight: float
    reason: str | None


def _logsumexp(values) -> float:
    values = tuple(values)
    peak = max(values, default=-math.inf)
    if peak == -math.inf:
        return peak
    return peak + math.log(math.fsum(math.exp(value - peak) for value in values))


def _group_tuples(edge: SpanEdge, *, master: bool, vocab_size: int):
    length = edge.master_length if master else edge.auxiliary_length
    groups = defaultdict(dict)
    seen = {}
    for match in edge.matches:
        spans = match.master if master else match.auxiliary
        for span in spans:
            ids, mass = span.ids, span.log_probability
            if len(ids) != length or any(not 0 <= token_id < vocab_size for token_id in ids):
                raise ValueError("invalid_tuple")
            if math.isnan(mass) or mass > 0:
                raise ValueError("invalid_log_mass")
            identity = (match.text, mass)
            if seen.setdefault(ids, identity) != identity:
                raise ValueError("conflicting_tuple")
            if mass != -math.inf:
                groups[match.text][ids] = mass
    return groups


def _tuple_indices(ids, rows: torch.Tensor) -> torch.Tensor:
    return torch.tensor(list(ids), dtype=torch.long, device=rows.device).T.contiguous()


def _supported(groups, rows: torch.Tensor) -> bool:
    ids = [ids for group in groups.values() for ids in group]
    if not ids:
        return True
    values = rows.gather(1, _tuple_indices(ids, rows))
    return bool(((values > 0) & torch.isfinite(values)).all())


def project_edge(edge: SpanEdge, master: torch.Tensor, auxiliary: torch.Tensor) -> SpanProjection:
    """Normalize the auxiliary evidence for one fixed-start, fixed-length edge."""
    if not edge.matches:
        return SpanProjection(0.0, 0.0, {}, "no_matches")
    try:
        master_groups = _group_tuples(edge, master=True, vocab_size=master.shape[1])
        auxiliary_groups = _group_tuples(edge, master=False, vocab_size=auxiliary.shape[1])
    except ValueError as error:
        return SpanProjection(0.0, 0.0, {}, str(error))

    texts = sorted({match.text for match in edge.matches})
    master_text = {text: _logsumexp(master_groups[text].values()) for text in texts}
    auxiliary_text = {text: _logsumexp(auxiliary_groups[text].values()) for text in texts}
    log_master = _logsumexp(master_text.values())
    log_auxiliary = _logsumexp(auxiliary_text.values())
    if max(log_master, log_auxiliary) > math.log1p(1e-6):
        return SpanProjection(0.0, 0.0, {}, "invalid_coverage")

    master_coverage = math.exp(min(0.0, log_master))
    auxiliary_coverage = math.exp(min(0.0, log_auxiliary))
    if any(-math.inf in masses.values() for masses in (master_text, auxiliary_text)):
        return SpanProjection(master_coverage, auxiliary_coverage, {}, "zero_support")
    if master_coverage == 0 or auxiliary_coverage == 0:
        return SpanProjection(master_coverage, auxiliary_coverage, {}, "coverage_underflow")
    if not (_supported(master_groups, master) and _supported(auxiliary_groups, auxiliary)):
        return SpanProjection(master_coverage, auxiliary_coverage, {}, "invalid_native_support")

    probabilities = {}
    for text in texts:
        log_text_share = auxiliary_text[text] - log_auxiliary
        for ids, log_mass in sorted(master_groups[text].items()):
            log_tuple_share = log_mass - master_text[text]
            probabilities[ids] = math.exp(log_text_share + log_tuple_share)
    if not math.isclose(math.fsum(probabilities.values()), 1.0, abs_tol=1e-10, rel_tol=0):
        return SpanProjection(master_coverage, auxiliary_coverage, {}, "invalid_projection")
    return SpanProjection(master_coverage, auxiliary_coverage, probabilities)


@torch.no_grad()
def fuse_spans(
    rows: NativeRows,
    alignments: tuple[tuple[MaskRegion, Alignment], ...],
    auxiliary_weight: float,
    *,
    coverage_weighted: bool = True,
) -> tuple[torch.Tensor, tuple[EdgeFusion, ...]]:
    """Mix normalized sparse projections into the packed master rows."""
    if not 0 <= auxiliary_weight <= 1:
        raise ValueError("Auxiliary weight must be in [0, 1]")
    dtype = torch.promote_types(rows.master.dtype, torch.float32)
    fused = rows.master.to(dtype=dtype, copy=True)
    invalid_auxiliary = set(rows.invalid_auxiliary_rows)
    seen_master = set()
    seen_auxiliary = set()
    diagnostics = []
    for region, alignment in alignments:
        if region not in rows.regions:
            raise ValueError("Alignment region is outside the active native rows")
        for edge in alignment.matches:
            j = region.rows.start + edge.master_start
            i = region.rows.start + edge.auxiliary_start
            r, s = edge.master_length, edge.auxiliary_length
            if not (region.rows.start <= j < j + r <= region.rows.stop
                    and region.rows.start <= i < i + s <= region.rows.stop):
                raise ValueError("Selected span crosses its native region")
            master_indices = range(j, j + r)
            auxiliary_indices = range(i, i + s)
            if seen_master.intersection(master_indices) or seen_auxiliary.intersection(auxiliary_indices):
                raise ValueError("Selected spans reuse native rows")
            seen_master.update(master_indices)
            seen_auxiliary.update(auxiliary_indices)

            if invalid_auxiliary.intersection(auxiliary_indices):
                projection = SpanProjection(0.0, 0.0, {}, "invalid_auxiliary_rows")
            else:
                projection = project_edge(edge, rows.master[j:j + r], rows.auxiliary[i:i + s])
            weight, reason = 0.0, projection.reason
            if reason is None:
                weight = auxiliary_weight
                if coverage_weighted:
                    weight *= min(projection.master_coverage, projection.auxiliary_coverage)
                if auxiliary_weight > 0 and weight < torch.finfo(dtype).tiny:
                    weight, reason = 0.0, "weight_underflow"
                if weight > 0:
                    ids = _tuple_indices(projection.auxiliary_on_master, fused)
                    values = fused.new_tensor(list(projection.auxiliary_on_master.values()))
                    target = fused[j:j + r]
                    target.mul_(1 - weight)
                    target.scatter_add_(1, ids, (values * weight).expand(r, -1))
            diagnostics.append(EdgeFusion(
                region, edge, projection.master_coverage, projection.auxiliary_coverage,
                weight, reason,
            ))
    return fused, tuple(diagnostics)
