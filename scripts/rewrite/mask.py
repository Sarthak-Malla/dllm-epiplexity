"""Hide half of the words of a draft, the same words for both models (CPU).

Not run directly. Used by jobs.py (draw) and fill.py (place). Tests:
    python -m pytest scripts/tests/test_rewrite.py -q --noconftest
Earlier rewrites hid tokens, and the two tokenizers split text differently, so the
models saw different halves of the same draft. Words are the same for both.
"""

import hashlib
import random
import re


def draw(text: str, spans: list, ratio: float, seed: str) -> dict:
    """Choose what to hide. Returns character pieces [left, right, hidden] and where the free ending starts.

    Words that touch an answer are always hidden, plus a random share of the others.
    From the last answer on, the text is replaced by free slots. Without an answer to
    hide, the free slots come after the whole text.
    """
    end = len(text[: spans[-1][0]].rstrip()) if spans else len(text.rstrip())
    words = [m.span() for m in re.finditer(r"\s*\S+", text[:end])]
    answers = {w for w in words if any(w[0] < right and left < w[1] for left, right in spans)}
    free = [w for w in words if w not in answers]
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))
    hidden = answers | set(rng.sample(free, round(ratio * len(free))))
    pieces: list[list] = []
    for left, right in words:
        if pieces and pieces[-1][2] == ((left, right) in hidden):
            pieces[-1][1] = right
        else:
            pieces.append([left, right, (left, right) in hidden])
    return {"pieces": pieces, "end": end, "free_words": len(free)}


def place(text: str, mask: dict, encode, slots: int) -> tuple[list[int], list[int], int]:
    """Return (tokens, hidden positions, tail start). Each piece is encoded alone, so no token crosses a border."""
    tokens, hidden = [], []
    for left, right, is_hidden in mask["pieces"]:
        piece = encode(text[left:right])
        hidden += range(len(tokens), len(tokens) + len(piece)) if is_hidden else []
        tokens += piece
    slots = max(slots, len(encode(text[mask["end"] :])) + 1)
    return tokens, hidden + list(range(len(tokens), len(tokens) + slots)), len(tokens)
