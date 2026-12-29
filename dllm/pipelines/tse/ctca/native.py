"""SA-CTCA native inputs. Run python -m pytest scripts/tests/test_ctca_native.py."""

import math
from dataclasses import dataclass, fields

import torch

from .canvas import ModelCanvasView

CTCA_ALIGNMENTS = ("legacy", "c1", "c2", "c3", "c4")


def validate_span_sampling(
    *, selection_mode, weighting_mode, temperature, remasking, stochastic_transfer,
    capture_logits, trace_distributions=False, alpha,
):
    if (selection_mode != "tse" or weighting_mode != "static" or temperature != 0
            or remasking != "low_confidence" or stochastic_transfer):
        raise ValueError("SA-CTCA requires TSE selection, static weighting and greedy transfers")
    if capture_logits or trace_distributions:
        raise ValueError("SA-CTCA supports summary traces instead of legacy distribution capture")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")

@dataclass(frozen=True)
class SpanSearchConfig:
    top_k: int = 32
    max_length: int = 3
    beam: int = 16
    band: int = 3
    threshold: float = 0.5
    master_gap: float = 0.0
    auxiliary_gap: float = 0.0
    shift_penalty: float = 0.0

    @classmethod
    def from_options(cls, options):
        """Read the ctca_span_* options shared by evaluation and smoke."""
        values = {}
        for field in fields(cls):
            value = options.get(f"ctca_span_{field.name}", field.default)
            # Keep numeric types for validation, including fractional integer arguments.
            values[field.name] = type(field.default)(value) if isinstance(value, str) else value
        return cls(**values)

    def __post_init__(self):
        for size in (self.top_k, self.max_length, self.beam):
            if type(size) is not int or size < 1:
                raise ValueError("Search sizes must be positive integers")
        if type(self.band) is not int or self.band < 0:
            raise ValueError("Band must be a nonnegative integer")
        if not 0 <= self.threshold <= 1:
            raise ValueError("Threshold must be in [0, 1]")
        for penalty in (self.master_gap, self.auxiliary_gap, self.shift_penalty):
            if not math.isfinite(penalty) or penalty < 0:
                raise ValueError("Penalties must be finite and nonnegative")


def validate_schedule(
    counts: torch.Tensor, eligible: torch.Tensor, *, expected_rounds: int | None = None
) -> None:
    """Check a complete block schedule in execution order, including padded zeros."""
    if counts.ndim != 2 or counts.shape[1] < 1 or counts.shape[:1] != eligible.shape:
        raise ValueError("Unexpected schedule dimensions")
    if expected_rounds is not None and counts.shape[1] != expected_rounds:
        raise ValueError("Schedule length differs from the fixed round budget")
    if counts.dtype != torch.long or (counts < 0).any():
        raise ValueError("Transfer counts must be nonnegative int64 values")
    if not torch.equal(counts.sum(dim=1), eligible):
        raise ValueError("Schedule must resolve exactly the eligible masks")


@dataclass(frozen=True)
class MaskRegion:
    sample: int
    master_start: int
    auxiliary_start: int
    rows: slice  # Shared slice in the two packed probability matrices.


@dataclass(frozen=True)
class PositionCandidates:
    token_ids: torch.Tensor
    probabilities: torch.Tensor


def position_candidates(rows, special_ids, top_k: int) -> PositionCandidates:
    """Bound lexical search per mask without renormalizing retained evidence."""
    scores = rows.clone()
    excluded = [i for i in special_ids if 0 <= i < rows.shape[1]]
    scores[:, excluded] = 0
    k = min(top_k, scores.shape[1])
    values, ids = scores.topk(min(k + 1, scores.shape[1]), dim=1)
    # Resolve ties at the cutoff by ascending token ID, even on different devices.
    if values.shape[1] > k:
        cutoff = values[:, k]
        values, ids = values[:, :k], ids[:, :k]
        tied = (values[:, -1] == cutoff) & (cutoff > 0)
        for row in tied.nonzero().flatten().tolist():
            boundary = values[row] == cutoff[row]
            choices = (scores[row] == cutoff[row]).nonzero().flatten()
            ids[row, boundary] = choices[: int(boundary.sum())]
    order = ids.argsort(dim=1)
    ranked = values.gather(1, order).argsort(dim=1, descending=True, stable=True)
    order = order.gather(1, ranked)
    values = values.gather(1, order)
    ids = ids.gather(1, order)
    return PositionCandidates(ids.masked_fill(values == 0, -1), values)


@dataclass(frozen=True)
class NativeRows:
    master: torch.Tensor
    auxiliary: torch.Tensor
    master_candidates: PositionCandidates
    auxiliary_candidates: PositionCandidates
    master_positions: torch.Tensor
    auxiliary_positions: torch.Tensor
    regions: tuple[MaskRegion, ...]
    invalid_auxiliary_rows: tuple[int, ...]
    # Adjacent known token IDs (left, right) for each side of each region.
    boundaries: tuple[tuple[tuple[int | None, int | None], tuple[int | None, int | None]], ...] = ()


def region_boundaries(canvas, prompt_lens, max_new_tokens, views, regions, master_mask, aux_mask):
    """Read known tokens bordering each region in the two native canvases."""
    def neighbors(ids, start, stop, end, mask):
        left = int(ids[start - 1]) if start else None
        right = int(ids[stop]) if stop < end else None
        return (None if left == mask else left, None if right == mask else right)

    canvas = canvas.cpu()
    result = []
    for region in regions:
        view = views[region.sample]
        length = region.rows.stop - region.rows.start
        prompt = prompt_lens[region.sample]
        master_start = prompt + region.master_start
        aux_start = view.generation_start + region.auxiliary_start
        result.append((
            neighbors(canvas[region.sample], master_start, master_start + length,
                      prompt + max_new_tokens, master_mask),
            neighbors(view.input_ids, aux_start, aux_start + length,
                      view.generation_slice.stop, aux_mask),
        ))
    return tuple(result)


def validate_input(ids, model, tokenizer):
    config = model.config
    for name in ("max_sequence_length", "max_position_embeddings"):
        limit = getattr(config, name, None)
        if limit is not None and ids.shape[1] > limit:
            raise ValueError(f"Native sequence exceeds {name}={limit}")
    for name in ("mask_token_id", "pad_token_id", "eos_token_id"):
        token_id = getattr(tokenizer, name, None)
        if token_id is None and name != "mask_token_id":
            continue
        if not isinstance(token_id, int) or not 0 <= token_id < config.vocab_size:
            raise ValueError(f"Invalid {name}")
    if ((ids < 0) | (ids >= config.vocab_size)).any():
        raise ValueError("Native token ID outside vocabulary")


def paired_positions(
    views: list[ModelCanvasView],
    prompt_lens,
    master_mask: torch.Tensor,
    auxiliary_mask_id: int,
    block: range,
):
    """Check the entire mask map, then pack active pairs in master row-major order."""
    master_positions = []
    auxiliary_positions = []
    regions = []
    cpu_mask = master_mask.cpu()
    for sample, view in enumerate(views):
        prompt = prompt_lens[sample]
        master_slots = cpu_mask[sample].nonzero().flatten().tolist()
        native = view.input_ids[view.generation_slice]
        native_slots = (native == auxiliary_mask_id).nonzero().flatten().tolist()
        pairs = view.mask_pairs
        if ([prompt + j for j, _ in pairs] != master_slots
                or [i for _, i in pairs] != native_slots):
            raise ValueError("Inconsistent native mask correspondence")

        active = [(j, i) for j, i in pairs if j in block]
        start = 0
        base = len(master_positions)
        for index, (j, i) in enumerate(active):
            master_positions.append((sample, prompt + j))
            auxiliary_positions.append((sample, view.generation_start + i))
            if index + 1 == len(active) or active[index + 1] != (j + 1, i + 1):
                rows = slice(base + start, len(master_positions))
                regions.append(MaskRegion(sample, *active[start], rows))
                start = index + 1

    def coordinates(positions):
        return torch.tensor(positions, dtype=torch.long, device=master_mask.device).reshape(-1, 2)

    return coordinates(master_positions), coordinates(auxiliary_positions), tuple(regions)
