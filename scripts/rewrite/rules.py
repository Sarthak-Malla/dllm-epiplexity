"""Decisions and tests for the rewrite experiments. No model code and no files (CPU).

Not run directly. Used by control.py and loop.py. Tests:
    python -m pytest scripts/tests/test_rewrite.py -q --noconftest
The decision rules of each stage are fixed in experiments/rewrite_agreement/README.md.
"""

import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "referee"))
from referee import mcnemar, settle  # noqa: E402, F401


def confirm(current, first, second) -> str:
    """Compare the answer of a draft with the answers of its two rewrites.

    stop: both rewrites return the draft's answer. move: both reach the same other
    answer. retry: anything else. An unreadable answer (None) never matches.
    """
    if first is None or first != second:
        return "retry"
    return "stop" if first == current else "move"


def sign_flip(gaps: list[int]) -> float:
    """Exact two-sided p for a sum of per-question gaps, each equally likely to have either sign.

    Two drafts of one question are not independent, so their gaps are added first.
    With gaps of one this is the exact McNemar test.
    """
    gaps = [g for g in gaps if g]
    ways = Counter({0: 1})
    for gap in gaps:
        step = Counter()
        for total, count in ways.items():
            step[total + gap] += count
            step[total - gap] += count
        ways = step
    return sum(count for total, count in ways.items() if abs(total) >= abs(sum(gaps))) / 2 ** len(gaps)


def paired(new: list[bool], old: list[bool]) -> dict:
    fixes, breaks = sum(a and not b for a, b in zip(new, old)), sum(b and not a for a, b in zip(new, old))
    return {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)}


def by_question(records: list[dict]) -> dict:
    groups: dict = {}
    for r in records:
        groups.setdefault(r["doc_id"], []).append(r)
    return groups


def check_quality(records: list[dict], arm: str) -> float:
    """Share of right drafts whose answer survives the second rewrite, minus that share for wrong drafts."""
    kept = {True: [], False: []}
    for r in records:
        kept[r["draft_right"]].append(r[f"{arm}_kept"])
    return sum(kept[True]) / len(kept[True]) - sum(kept[False]) / len(kept[False])


def check_gap(sets: dict[str, list[dict]], draws: int = 2000, seed: int = 42) -> dict:
    """Pair minus author in check quality, averaged over sets, with a 95% interval over questions."""

    def gap(groups):
        return sum(check_quality(g, "pair") - check_quality(g, "author") for g in groups) / len(groups)

    rng, samples = random.Random(seed), []
    questions = [list(by_question(records).values()) for records in sets.values()]
    for _ in range(draws):
        samples.append(gap([[r for q in rng.choices(group, k=len(group)) for r in q] for group in questions]))
    samples.sort()
    return {"gap": gap(list(sets.values())), "low": samples[int(0.025 * draws)], "high": samples[int(0.975 * draws) - 1],
            "ahead_on": sum(check_quality(r, "pair") > check_quality(r, "author") for r in sets.values())}
