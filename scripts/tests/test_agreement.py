"""Run with python -m pytest scripts/tests/test_agreement.py (CPU, no model)."""

import random
import sys
from pathlib import Path

import pytest

AGREEMENT = Path(__file__).resolve().parents[1] / "agreement"
sys.path.insert(0, str(AGREEMENT))
from analyze import analyze, mcnemar, number, vote  # noqa: E402


def test_vote_stops_at_first_repeat():
    runs = [{0: a} for a in (5.0, 7.0, 7.0, 5.0)]
    assert vote(runs, 0) == (7.0, 3)
    assert vote([{0: 5.0}, {0: 5.0}, {0: 7.0}], 0) == (5.0, 2)


def test_vote_falls_back_and_ignores_missing_answers():
    assert vote([{0: 5.0}, {0: 6.0}, {0: 7.0}], 0) == (5.0, 3)
    assert vote([{0: None}, {0: None}, {0: 7.0}, {0: 7.0}], 0) == (7.0, 4)


def test_number_and_mcnemar():
    assert number("$1,234.") == 1234 and number("18") == 18 and number("x") is None
    assert mcnemar(0, 0) == 1 and mcnemar(5, 5) == 1 and mcnemar(10, 0) == pytest.approx(2 / 1024)


def synthetic(dream_copies_llada: bool):
    """LLaDA repeats its own mistakes. Dream either shares them or errs independently."""
    rng = random.Random(0)
    gold = {d: 1.0 for d in range(600)}
    llada_bad = {d for d in gold if rng.random() < 0.3}
    dream_bad = llada_bad if dream_copies_llada else {d for d in gold if rng.random() < 0.3}
    runs = {}
    for m, bad in (("L", llada_bad), ("D", dream_bad)):
        for v in (1, 2, 3, 4):
            wrong = 2.0 if m == "L" or dream_copies_llada else 3.0
            runs[m, v] = {d: (wrong if rng.random() < 0.7 else 1.0) if d in bad else 1.0 for d in gold}
    return runs, gold


def test_decision_needs_independent_errors():
    assert analyze(*synthetic(False), draws=200)["go"]
    assert not analyze(*synthetic(True), draws=200)["go"]


@pytest.mark.parametrize("variant", [1, 2, 3, 4])
def test_prompt_shows_its_five_examples(variant):
    tasks = pytest.importorskip("lm_eval.tasks")
    manager = tasks.TaskManager(include_path=str(AGREEMENT / "tasks"), include_defaults=False)
    name = f"gsm8k_vote_p{variant}"
    task = tasks.get_task_dict([name], manager)[name]
    task.set_fewshot_seed(1234)
    shots = task.config.fewshot_config["samples"]()
    prompt = str(task.fewshot_context(task.test_docs()[0], 5))
    assert len(task.test_docs()) == 1319 and len(shots) == 5
    assert all(f"Q: {s['question']}\nA: {s['target']}" in prompt for s in shots)
    assert prompt.count("Q: ") == 6 and prompt.endswith("\nA:")
