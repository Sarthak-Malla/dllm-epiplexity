"""Discover lexical SA-CTCA spans. Run python -m pytest scripts/tests/test_ctca_candidates.py."""

import heapq
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import torch

from .native import MaskRegion, NativeRows, SpanSearchConfig


@dataclass(frozen=True)
class TokenSpan:
    ids: tuple[int, ...]
    log_probability: float


@dataclass(frozen=True)
class TextMatch:
    text: bytes
    master: tuple[TokenSpan, ...]
    auxiliary: tuple[TokenSpan, ...]


@dataclass(frozen=True)
class SpanEdge:
    master_start: int
    auxiliary_start: int
    master_length: int
    auxiliary_length: int
    matches: tuple[TextMatch, ...]


@dataclass(frozen=True)
class RegionCandidates:
    region: MaskRegion
    edges: tuple[SpanEdge, ...]
    length_rejections: int


class _Lexicon:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.special = set(getattr(tokenizer, "all_special_ids", ()))
        for name in ("mask_token_id", "pad_token_id", "eos_token_id"):
            self.special.add(getattr(tokenizer, name, None))
        self.assigned = set(tokenizer.get_vocab().values())
        # Caches belong to one tokenizer instance and one discovery call.
        self.decode = lru_cache(maxsize=4096)(self._decode)
        self.encode = lru_cache(maxsize=4096)(self._encode)

    def _decode(self, ids: tuple[int, ...]) -> str:
        return self.tokenizer.decode(
            list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
        )

    def _encode(self, text: str) -> tuple[int, ...]:
        return tuple(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def text(self, ids, left, right) -> str | None:
        if not ids or any(i in self.special or i not in self.assigned for i in ids):
            return None
        prefix = () if left is None else (left,)
        suffix = () if right is None else (right,)
        try:
            text = self.decode(ids)
            if not text or "\ufffd" in text:
                return None
            text.encode("utf-8", errors="strict")
            expected = self.decode(prefix) + text + self.decode(suffix)
            if "\ufffd" in expected or self.decode(prefix + ids + suffix) != expected:
                return None
            # A different canonical segmentation can still preserve the bytes.
            canonical = self.encode(text)
            if (not canonical or self.special.intersection(canonical)
                    or self.decode(canonical) != text):
                return None
            if self.decode(prefix + canonical + suffix) != expected:
                return None
        except (UnicodeError, ValueError, OverflowError):
            return None
        return text


def _beam_spans(seed_ids, probabilities, config):
    for start in range(len(seed_ids)):
        beam = [(0.0, ())]
        for stop in range(start, min(start + config.max_length, len(seed_ids))):
            seeds = [
                (token_id, math.log(probability))
                for token_id, probability in zip(seed_ids[stop], probabilities[stop])
                if token_id >= 0 and probability > 0
            ]
            expanded = (
                (score - log_p, ids + (token_id,))
                for score, ids in beam
                for token_id, log_p in seeds
            )
            # Keep all first-position seeds. Cap the beam for subsequent extensions.
            if stop == start:
                ranked = sorted(expanded)
            else:
                ranked = heapq.nsmallest(config.beam, expanded)
            for score, ids in ranked:
                yield start, ids, -score
            beam = ranked[:config.beam]
            if not beam:
                break


def _band(start, size, width):
    return range(max(0, start - width), min(size, start + width + 1))


def _context(start, length, size, boundary):
    return (boundary[0] if start == 0 else None,
            boundary[1] if start + length == size else None)


def _add_counterparts(source, target, lexicon, boundary, rows, config):
    size, vocab = rows.shape
    proposals = {}
    length_rejections = 0
    for start, groups in enumerate(source):
        for text in groups:
            try:
                ids = lexicon.encode(text)
            except (UnicodeError, ValueError, OverflowError):
                continue
            if len(ids) > config.max_length:
                length_rejections += 1
                continue
            if not ids or any(i < 0 or i >= vocab for i in ids):
                continue
            for position in _band(start, size, config.band):
                if position + len(ids) <= size:
                    proposals[(position, ids)] = text

    accepted = [
        (start, ids, text)
        for (start, ids), text in proposals.items()
        if lexicon.text(ids, *_context(start, len(ids), size, boundary)) == text
    ]
    if not accepted:
        return length_rejections

    # Gather just the requested native probabilities in a single device transfer.
    coordinates = {
        (start + offset, token_id)
        for start, ids, _ in accepted
        for offset, token_id in enumerate(ids)
    }
    coordinates = sorted(coordinates)
    indices = torch.tensor(coordinates, dtype=torch.long, device=rows.device)
    values = rows[indices[:, 0], indices[:, 1]].tolist()
    scores = {
        coordinate: math.log(value)
        for coordinate, value in zip(coordinates, values)
        if value > 0 and math.isfinite(value)
    }
    for start, ids, text in accepted:
        logs = [scores.get((start + offset, token_id), -math.inf)
                for offset, token_id in enumerate(ids)]
        log_probability = sum(logs)
        if math.isfinite(log_probability):
            target[start][text].setdefault(ids, log_probability)
    return length_rejections


def _edges(master, auxiliary, band):
    for j, master_texts in enumerate(master):
        for i in _band(j, len(auxiliary), band):
            auxiliary_texts = auxiliary[i]
            groups = defaultdict(list)
            for text in sorted(master_texts.keys() & auxiliary_texts.keys()):
                master_lengths = _by_length(master_texts[text])
                auxiliary_lengths = _by_length(auxiliary_texts[text])
                for r, master_spans in master_lengths.items():
                    for s, auxiliary_spans in auxiliary_lengths.items():
                        groups[r, s].append(
                            TextMatch(text.encode("utf-8"), master_spans, auxiliary_spans)
                        )
            for (r, s), matches in sorted(groups.items()):
                yield SpanEdge(j, i, r, s, tuple(matches))


def _by_length(tuples):
    groups = defaultdict(list)
    for ids, score in sorted(tuples.items()):
        groups[len(ids)].append(TokenSpan(ids, score))
    return {length: tuple(spans) for length, spans in groups.items()}


def discover_candidates(
    rows: NativeRows,
    master_tokenizer,
    auxiliary_tokenizer,
    config: SpanSearchConfig = SpanSearchConfig(),
) -> tuple[RegionCandidates, ...]:
    """Return exact matches with region-local coordinates and original tuple log mass."""
    lexicons = (_Lexicon(master_tokenizer), _Lexicon(auxiliary_tokenizer))
    distributions = (rows.master, rows.auxiliary)
    seeds = [
        (candidates.token_ids[:, :config.top_k].tolist(),
         candidates.probabilities[:, :config.top_k].tolist())
        for candidates in (rows.master_candidates, rows.auxiliary_candidates)
    ]
    output = []
    for index, region in enumerate(rows.regions):
        size = region.rows.stop - region.rows.start
        boundary = rows.boundaries[index] if rows.boundaries else ((None, None), (None, None))
        discovered = []
        for (ids, scores), lexicon, limits in zip(seeds, lexicons, boundary):
            groups = [defaultdict(dict) for _ in range(size)]
            for start, span, log_p in _beam_spans(ids[region.rows], scores[region.rows], config):
                text = lexicon.text(span, *_context(start, len(span), size, limits))
                if text is not None:
                    groups[start][text][span] = log_p
            discovered.append(groups)

        # Both proposal directions see the same original seed sets.
        master, auxiliary = discovered
        master_matches = [defaultdict(dict, {key: value.copy() for key, value in slot.items()})
                          for slot in master]
        auxiliary_matches = [defaultdict(dict, {key: value.copy() for key, value in slot.items()})
                             for slot in auxiliary]
        rejected = _add_counterparts(master, auxiliary_matches, lexicons[1], boundary[1],
                                     distributions[1][region.rows], config)
        rejected += _add_counterparts(auxiliary, master_matches, lexicons[0], boundary[0],
                                      distributions[0][region.rows], config)
        output.append(RegionCandidates(
            region, tuple(_edges(master_matches, auxiliary_matches, config.band)), rejected
        ))
    return tuple(output)
