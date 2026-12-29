"""Run with python -m pytest scripts/tests/test_math500_fewshot.py (CPU, cached data)."""

from pathlib import Path

import pytest
from lm_eval.tasks import TaskManager, get_task_dict

TASKS = Path(__file__).resolve().parents[1] / "crosscheck" / "tasks"


@pytest.fixture(scope="module")
def task():
    manager = TaskManager(include_path=str(TASKS), include_defaults=False)
    loaded = get_task_dict(["math500_5shot"], manager)["math500_5shot"]
    loaded.set_fewshot_seed(1234)
    return loaded


def shots(task):
    return task.config.fewshot_config["samples"]()


def test_examples_score_as_correct(task):
    for shot in shots(task):
        answers = task.config.filter_list[0]["filter"][0]["filter_fn"]([[shot["solution"]]], [shot])
        assert task.config.process_results(shot, answers) == {"exact_match": 1}
        assert answers == [shot["answer"]]


def test_no_example_is_in_the_test_set(task):
    squash = lambda text: "".join(text.split())
    tests = {squash(d["problem"]) for d in task.test_docs()}
    assert len(task.test_docs()) == 500
    assert not tests & {squash(s["problem"]) for s in shots(task)}


def test_prompt_shows_five_solutions_then_the_question(task):
    doc = task.test_docs()[0]
    prompt = task.fewshot_context(doc, 5)
    text = prompt if isinstance(prompt, str) else str(prompt)
    assert text.count("Solve the following math problem.") == 6
    assert text.count("Final answer:") == 5
    assert text.endswith(doc["problem"] + "\nAnswer:")
    assert all(s["solution"] in text for s in shots(task))
