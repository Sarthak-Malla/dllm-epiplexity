"""Align prompt spans and committed prefixes. Run python -m counterfactual.tests.feedback on CPU."""
from dataclasses import dataclass

import torch

from .transfer import decode, translate


def spans(text, width=16):
    """Half-open UTF-8 intervals. Never split a code point at a span boundary."""
    if not text or width < 1 or "\ufffd" in text:
        raise ValueError("Expected nonempty, lossless text and a positive span width")
    start = end = 0
    result = []
    for char in text:
        size = len(char.encode())
        if end > start and end + size - start > width:
            result.append((start, end))
            start = end
        end += size
    return result + [(start, end)]


def prompt_weights(tok, ids, text, byte_decoder, width=16):
    """Return [span, token] reads and [token, span] writes for byte-level BPE prompts.

    LLaDA and Dream both use GPT-2 byte symbols. Pass Dream's byte_decoder for both.
    Match the exact user bytes once in the native wrapper. An ambiguous prompt or
    lossy normalization must be handled explicitly by the caller.
    """
    intervals = spans(text, width)
    added = set(tok.get_added_vocab().values())
    special = set(tok.all_special_ids)
    chunks = []
    for idx, piece in zip(ids, tok.convert_ids_to_tokens(ids), strict=True):
        chunk = piece.encode() if idx in added else bytes(byte_decoder[c] for c in piece)
        if not chunk:
            raise ValueError("Empty token")
        chunks.append(chunk)
    raw, user = b"".join(chunks), text.encode()
    start = raw.find(user)
    if raw != decode(tok, ids).encode() or start < 0 or raw.rfind(user) != start:
        raise ValueError("User text is missing, ambiguous or changed by tokenization")
    counts = torch.zeros(len(intervals), len(ids), dtype=torch.float32)
    left, j = -start, 0
    for i, chunk in enumerate(chunks):
        right = left + len(chunk)
        while j < len(intervals) and intervals[j][0] < right:
            lo, hi = intervals[j]
            overlap = min(hi, right) - max(lo, left)
            if overlap > 0:
                if ids[i] in special:
                    raise ValueError("Special token inside user text")
                counts[j, i] = overlap
            if hi > right:
                break
            j += 1
        left = right
    sizes = torch.tensor([hi-lo for lo,hi in intervals])
    if not torch.equal(counts.sum(1), sizes):
        raise ValueError("Incomplete user span")
    # A token straddling the wrapper gets only its user fraction on write.
    return counts / sizes[:, None], counts.T / torch.tensor([len(c) for c in chunks])[:, None]


@dataclass(frozen=True)
class Prefix:
    """Last accepted source and donor IDs. A failed read leaves both unchanged."""
    source: tuple = ()
    donor: tuple = ()

    def advance(self, source_tok, donor_tok, committed, capacity):
        """Return (next snapshot, status). Use a zero message on every failed read."""
        ids = tuple(committed)
        if ids[:len(self.source)] != self.source or len(ids) == len(self.source):
            raise ValueError("Prefix must extend the accepted source trajectory")
        new = translate(source_tok, donor_tok, list(ids[len(self.source):]))
        if not new:
            return self, "invalid"
        target = self.donor + tuple(new)
        if len(target) > capacity:
            return self, "overflow"
        if decode(donor_tok, list(target)) != decode(source_tok, list(ids)):
            return self, "mismatch"
        return Prefix(ids, target), "accepted"
