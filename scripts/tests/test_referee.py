"""Run with python -m pytest scripts/tests/test_referee.py --noconftest (CPU, no model)."""

import json
import sys
from pathlib import Path

import pytest

REFEREE = Path(__file__).resolve().parents[1] / "referee"
sys.path.insert(0, str(REFEREE))
from referee import cascade, disputes, load, mcnemar, number, report, settle  # noqa: E402

ORDER = ("a", "b", "c")


def run(answers: dict, gold: float = 1.0) -> dict:
    return {d: {"doc_id": d, "key": k, "right": int(k == gold), "text": str(k)} for d, k in answers.items()}


def test_settle_keeps_agreement_and_never_takes_a_new_answer():
    assert settle([5.0, 5.0, 7.0]) == (0, 2)
    assert settle([5.0, 7.0, 7.0]) == (1, 3)
    assert settle([5.0, 7.0, 5.0]) == (0, 3)
    assert settle([5.0, 7.0, 9.0]) == (0, 3)


def test_missing_answers_never_match():
    assert settle([None, None, 7.0]) == (0, 3)
    assert settle([None, 7.0, 7.0]) == (1, 3)


def test_cascade_returns_a_whole_saved_answer():
    picks = cascade({"a": run({0: 5.0, 1: 1.0}), "b": run({0: 1.0, 1: 1.0}), "c": run({0: 1.0})}, ORDER)
    assert picks[0]["source"] == "b" and picks[0]["text"] == "1.0" and picks[1]["used"] == 2


@pytest.mark.parametrize("first", [5.0, None])
def test_cascade_rejects_an_unsettled_question_without_referee(first):
    with pytest.raises(ValueError, match="no referee"):
        cascade({"a": run({0: first}), "b": run({0: None}), "c": {}}, ORDER)


def test_disputes_are_sorted_dataset_ids():
    base = run({9: 1.0, 3: None, 5: 2.0})
    assert disputes(base, [run({9: 1.0, 3: None, 5: 4.0})]) == [3, 5]
    with pytest.raises(ValueError, match="different questions"):
        disputes(base, [run({9: 1.0})])


def test_load_matches_by_question_hash(tmp_path):
    row = {"doc_id": 7, "doc_hash": "h", "filtered_resps": ["$1,234."], "resps": [["so $1,234."]], "target": "1234"}
    (tmp_path / "samples_x.jsonl").write_text(json.dumps(row) + "\n")
    assert load(tmp_path) == {"h": {"doc_id": 7, "key": 1234.0, "right": 1, "text": "so $1,234."}}


def test_report_counts_fixes_breaks_and_cost():
    n = range(40)
    runs = {"llada1": run({d: 1.0 if d < 20 else 2.0 for d in n}), "dream1": run({d: 1.0 for d in n}),
            "llada2": run({d: 1.0 if d < 20 else 2.0 for d in n}),
            "llada3": run({d: 1.0 for d in range(20, 40)}), "fusion1": run({d: 1.0 for d in range(20, 40)})}
    out, picks = report(runs)
    main = out["ensembles"]["referee"]
    assert main["vs_llada"]["fixes"] == 20 and main["vs_llada"]["breaks"] == 0 and main["correct"] == 40
    assert main["passes_per_question"] == (20 * 128 + 20 * 256) / 40
    assert out["ensembles"]["llada_only"]["correct"] == 20
    assert out["pass_fixes_over_breaks"] and out["pass_second_model_needed"] and len(picks) == 40


def test_number_and_mcnemar():
    assert number("$1,234.") == 1234 and number("x") is None
    assert mcnemar(0, 0) == 1 and mcnemar(10, 0) == pytest.approx(2 / 1024)


def test_fresh_ids_are_frozen():
    ids = json.loads((REFEREE / "tasks" / "fresh_ids.json").read_text())
    assert len(set(ids)) == 800 and ids == sorted(ids) and 0 <= ids[0] and ids[-1] < 7473


@pytest.mark.parametrize("variant", [1, 2, 3])
def test_prompt_shows_its_five_examples(variant):
    tasks = pytest.importorskip("lm_eval.tasks")
    manager = tasks.TaskManager(include_path=str(REFEREE / "tasks"), include_defaults=False)
    name = f"gsm8k_fresh_p{variant}"
    task = tasks.get_task_dict([name], manager)[name]
    task.set_fewshot_seed(1234)
    shots = task.config.fewshot_config["samples"]()
    docs = task.eval_docs
    prompt = str(task.fewshot_context(docs[3], 5))
    assert len(docs) == 7473 and len(shots) == 5
    assert all(f"Q: {s['question']}\nA: {s['target']}" in prompt for s in shots)
    assert prompt.count("Q: ") == 6 and prompt.endswith(docs[3]["question"] + "\nA:")
