"""Tests for the conversion test.

Run from the worktree root: python -m pytest scripts/tests/test_conversion.py -q --noconftest
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
from conversion import PEER, convert, cut, extract, hide, report  # noqa: E402
from refill import refill  # noqa: E402

TEXT = "She has 18 eggs. 9 * 2 = $18. The answer is 18."


def encode(text):
    return [ord(c) for c in text]


def row(llada, dream, fresh=None, gold=1.0, second=None):
    return {"doc_id": 0, "gold": gold, "dispute": llada is None or llada != dream, "reruns": [fresh, second, None],
            "drafts": {"llada": {"key": llada, "usable": True}, "dream": {"key": dream, "usable": True}}}


def fills(on_llada, on_dream):
    return {"llada": {"key": on_llada, "passes": 10}, "dream": {"key": on_dream, "passes": 10}}


def test_extract_and_cut():
    assert extract("so 3 + 4 = 7, total $1,234.") == 1234
    assert extract("The answer is 5") == 5
    assert extract("none") is None
    assert extract(cut("The answer is 5.\n\nQ: 9 apples")) == 5


def test_hide_removes_every_answer_mention():
    tokens, hidden, tail = hide(TEXT, 18.0, encode, 0.0, 16, "s")
    shown = "".join("_" if i in hidden else chr(t) for i, t in enumerate(tokens))
    assert shown == "She has __ eggs. 9 * 2 = $__. The answer is "
    assert tail == len(tokens) and hidden[-16:] == list(range(tail, tail + 16))


def test_hide_random_share_is_exact_and_repeatable():
    tokens, hidden, tail = hide(TEXT, 18.0, encode, 0.5, 16, "s")
    assert sum(p < tail for p in hidden) == 4 + round(0.5 * (len(tokens) - 4))
    assert hide(TEXT, 18.0, encode, 0.5, 16, "s")[1] == hidden
    assert hide(TEXT, 18.0, encode, 0.5, 16, "t")[1] != hidden


def test_hide_partial_numbers_stay_and_missing_answer_fails():
    tokens, hidden, _ = hide("180 and 1.8 give 18", 18.0, encode, 0.0, 4, "s")
    assert "".join(chr(t) for i, t in enumerate(tokens) if i not in hidden) == "180 and 1.8 give "
    with pytest.raises(ValueError):
        hide("no digits", 18.0, encode, 0.5, 4, "s")


@pytest.mark.parametrize("on_llada, on_dream, fresh, alone, full, passes", [
    (1.0, 1.0, None, 1.0, 1.0, 148),  # Only LLaDA's draft converts.
    (2.0, 2.0, None, 2.0, 2.0, 148),  # Only Dream's draft converts.
    (1.0, 2.0, 2.0, 1.0, 2.0, 212),  # Both convert, the fresh run decides.
    (2.0, 1.0, 9.0, 1.0, 1.0, 212),  # Neither converts, a new answer is ignored.
    (7.0, 5.0, 7.0, 1.0, 7.0, 212),  # The fresh run confirms a refilled answer.
    (None, None, None, 1.0, 1.0, 212),  # Missing answers never match.
])
def test_policy(on_llada, on_dream, fresh, alone, full, passes):
    result = convert(row(1.0, 2.0, fresh), fills(on_llada, on_dream))
    assert (result["alone"], result["full"], result["full_passes"]) == (alone, full, passes)


def test_draft_without_answer_cannot_win():
    assert convert(row(None, 2.0), fills(None, 2.0))["full"] == 2.0


def test_report_counts_peer_and_self_separately():
    rows = [{**row(1.0, 2.0, 5.0, gold=2.0, second=6.0), "doc_id": 0}, {**row(3.0, 3.0, gold=3.0), "doc_id": 1}]
    found = {(0, draft, filler): {"key": 2.0 if filler == PEER[draft] else 1.0, "passes": 10}
             for draft in PEER for filler in PEER}
    out = report(rows, found)
    assert {n: m["correct"] for n, m in out["methods"].items()} == {
        "llada": 1, "dream": 2, "one_rerun": 1, "two_reruns": 1, "with_llada15": 1,
        "peer_alone": 2, "peer_full": 2, "self_alone": 1, "self_full": 1}
    assert out["methods"]["peer_full"]["passes"] == (148 + 128) / 2
    assert out["tests"]["peer_full vs llada"] == {"fixes": 1, "breaks": 0, "p": 1.0}


def test_refill_order_and_untouched_tokens():
    torch = pytest.importorskip("torch")
    mask, end = 9, 8
    items = [{"ids": [1, 2, 0, 3, 0, 0, 0, 0], "start": 1, "hidden": [1, 3, 4, 5, 6], "tail": 5, "size": 7},
             {"ids": [1, 4, 0], "start": 1, "hidden": [1], "tail": 2, "size": 2}]
    seen = []

    def forward(ids, attention):
        seen.append(ids.clone())
        logits = torch.zeros(*ids.shape, 10)
        logits[..., mask], logits[..., end], logits[..., 5] = 50, 40, 20
        return logits

    first, second = refill(items, forward, mask, 0, [end], block=4, per_step=1)
    # Body slots reject end tokens, the free tail accepts them, masks never appear.
    assert first["tokens"] == [2, 5, 3, 5, 5, 8, 8] and first["passes"] == 5
    assert second["tokens"] == [4, 5] and second["passes"] == 1
    # The second block stays hidden until the first is finished.
    assert (seen[1][0, 5:8] == mask).all() and seen[2][0, 4] != mask
