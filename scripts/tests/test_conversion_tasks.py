"""Tests for the conversion test on MATH500, MBPP and HumanEval.

Run from the worktree root:
    PYTHONPATH=$PWD/.cache/math_verify_0.9.0 python -m pytest scripts/tests/test_conversion_tasks.py -q --noconftest
"""

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "conversion"))
import conversion  # noqa: E402
import conversion_tasks as ct  # noqa: E402
import refill_tasks  # noqa: E402

BODY = "    if x < 0:\n        return -x\n    return x\n"


def encode(text):
    return [ord(c) for c in text]


def shown(text, spans):
    tokens, hidden, _ = ct.hide(text, spans, encode, 0.0, 4, "s")
    return "".join("_" if i in hidden else chr(t) for i, t in enumerate(tokens))


@pytest.mark.parametrize("source, expected", [
    ("assert f([1, 2]) == 3", "f([1, 2])"),
    ("assert set(f(1)) == set([2])", "set(f(1))"),
    ("assert round(f(1), 2) == 0.5", "round(f(1), 2)"),
    ("assert math.isclose(f(1), 5.0, rel_tol=0.1)", "f(1)"),  # The expected value must not leak.
    ("assert not f(1)", "f(1)"),
    ("assert sum(10, 15) == 6", "sum(10, 15)"),
    ("f(3)", "f(3)"),
    ("not python(", None),
])
def test_input_never_holds_the_expected_value(source, expected):
    assert ct.input_of(source) == expected


def test_humaneval_inputs():
    doc = {"task_id": "x", "entry_point": "tri", "prompt": 'def tri(n):\n    """\n    tri(1) = 3\n    tri(n) = tri(n - 1)\n    tri(3) = 8\n    """\n'}
    assert ct.inputs("humaneval", doc) == ["tri(1)", "tri(3)"]
    assert ct.inputs("humaneval", {"task_id": "HumanEval/147"}) == ["get_max_triples(5)"]


def test_programs_match_by_output():
    calls = ["f(1)", "f(4)"]
    double, add, wrong = "def f(x):\n    return x * 2", "def f(x):\n    return float(x + x)", "def f(x):\n    return x + 1"
    assert ct.label(("mbpp", "", calls, [double, add, wrong, "def f(x)", "def f(x):\n    pass"])) == [0, 0, 2, None, None]
    assert ct.run_program("def f(x):\n    return {3, x}", ["f(1)", "f('a' + 1)"]) == ["set(1, 3)", None]
    assert ct.run_program("def f(x):\n    return (x, [x])", ["f(1)"]) != ct.run_program("def f(x):\n    return [x, [x]]", ["f(1)"])


def test_code_hides_every_return_value():
    before = "def f(x):\n"
    spans = ct.spans_of("humaneval", before, BODY)
    assert shown(BODY, spans) == "    if x < 0:\n        return___\n    return"
    assert ct.spans_of("mbpp", "", "def f(:") == []
    assert ct.spans_of("mbpp", "", "x = 1\nprint(x)") == [(6, 14)]
    text = "def f():\n    return 'é' + g(\n        1)\n"
    assert text[slice(*ct.spans_of("mbpp", "", text)[-1])] == " 'é' + g(\n        1)"


def test_math_mentions():
    text = r"$\dfrac{1}{2}$ of 21 is not 1. So $\frac{1}{2}$"
    assert [text[a:b] for a, b in ct.mentions(text, r"\frac{1}{2}")] == [r"\dfrac{1}{2}", r"\frac{1}{2}"]
    assert [text[a:b] for a, b in ct.mentions(text, "1")] and "21" not in [text[a - 1 : b] for a, b in ct.mentions(text, "1")]
    assert ct.mentions("1,234 and 1234", "1234")[0][0] in (0, 10)
    assert ct.mentions(text, "x" * 200) == []


def test_math_answers_match_symbolically():
    pytest.importorskip("math_verify")
    texts = [r"So $\boxed{\frac{1}{2}}$", "Final answer: $0.5$", r"$\boxed{3}$", ""]
    assert ct.label(("math500", "", [], texts)) == [0, 0, 2, None]
    assert ct.grade((r"\frac{1}{2}", texts[1])) and not ct.grade((r"\frac{1}{2}", texts[2]))


def test_clean_keeps_indentation_and_stops():
    assert ct.clean("humaneval", "\n    return 1\n```\nText") == "    return 1"
    assert ct.clean("humaneval", "    return 1\ndef g():") == "    return 1"
    assert ct.clean("math500", " 5 \nProblem: 6") == "5 \n"


def test_policy_matches_the_gsm8k_policy():
    """Same choice as conversion.convert when LLaDA is the base."""
    for a in (1, 2, None):
        for b in (1, 2, 3, None):
            for fresh in (1, 2, 3, 9, None):
                row = {"drafts": {"llada": {"key": 1}, "dream": {"key": 2}}, "reruns": [fresh]}
                old = conversion.convert(row, {"llada": {"key": a, "passes": 0}, "dream": {"key": b, "passes": 0}})
                ids = {"llada": 1, "dream": 2, "on llada": a, "on dream": b, "r1": fresh}
                new = ct.decide(ids, "llada")
                assert (ids[new["alone"]], ids[new["full"]], new["won"]) == (old["alone"], old["full"], old["won"])


def test_report_counts(monkeypatch):
    monkeypatch.setattr(ct, "label", lambda job: [int(t) if t else None for t in job[3]])
    monkeypatch.setattr(ct, "every", lambda function, jobs: [function(j) for j in jobs])
    draft = lambda text, right: {"text": text, "right": right, "usable": True, "spans": [[0, 1]]}  # noqa: E731
    row = {"doc_id": 0, "hash": "h", "dispute": True, "before": "", "calls": [], "drafts": {"llada": draft("1", True), "dream": draft("2", False)}}
    same = {**row, "doc_id": 1, "dispute": False, "drafts": {"llada": draft("5", True), "dream": draft("5", True)}}
    # Dream turns LLaDA's draft back into LLaDA's answer, and LLaDA does not keep Dream's.
    fills = {(0, d, f): {"text": "1" if f != d else "7", "passes": 10} for d in ct.PEER for f in ct.PEER}
    rerun = {d: {"hash": "h", "text": "9", "right": False} for d in (0, 1)}
    clock = {"llada": 3600, "dream": 1800, "r1": 360, "r2": 360, "r3": 360} | {k: 36 if k[1] != k[2] else 72 for k in fills}
    out = ct.report("mbpp", [row, same], fills, {n: rerun for n in ct.RERUNS}, clock)
    counts = {n: m["correct"] for n, m in out["methods"].items()}
    assert counts == {"llada": 2, "dream": 1, "either_draft_right": 2, "two_reruns": 1, "self_vote": 0,
                      "peer_alone": 2, "peer_full": 2, "self_alone": 1, "self_full": 1}
    assert out["methods"]["peer_full"]["passes"] == 512 + 10
    assert out["methods"]["self_full"]["passes"] == 512 + (20 + 256) / 2
    assert out["outcomes"]["peer"] == {"only llada's draft": {"questions": 1, "llada_right": 1, "dream_right": 0}}
    # Two runs per question, plus refills on the dispute and the tie-breaker only when it is used.
    hours = {n: m["gpu_hours"] for n, m in out["methods"].items()}
    assert (hours["dream"], hours["peer_full"], hours["self_full"]) == (1.0, 3.02, 3.14)
    # The dispute uses all four runs, the agreement stops after two.
    assert hours["two_reruns"] == 3.2
    assert out["pass_beats_reruns"] is False
    assert "peer_full" not in ct.report("mbpp", [row, same], fills, {})["methods"]


def test_build_starts_code_on_a_new_line():
    row = {"task": "humaneval", "doc_id": 0, "prompts": {"dream": "P"},
           "drafts": {"llada": {"text": BODY, "spans": ct.spans_of("humaneval", "def f(x):\n", BODY)}}}
    item = refill_tasks.build(row, "llada", "dream", encode, Namespace(ratio=0.5, answer_slots=32, seed=1))
    assert item["ids"][:2] == encode("P\n") and item["start"] == 2
    assert item["size"] - item["tail"] == 32 and len(item["ids"]) == item["start"] + item["size"]


def test_wall_time_is_shared_by_passes(tmp_path, monkeypatch):
    ticks = iter([10.0, 16.0])
    monkeypatch.setattr(refill_tasks.time, "perf_counter", lambda: next(ticks))
    path = tmp_path / "dream.times.jsonl"
    items = [{"doc_id": 0, "draft": "llada"}, {"doc_id": 1, "draft": "dream"}]
    results = [{"passes": 10}, {"passes": 20}]
    assert refill_tasks.timed(lambda batch, block: results, path)(items, 32) == results
    assert [json.loads(line)["seconds"] for line in path.open()] == [2.0, 4.0]
