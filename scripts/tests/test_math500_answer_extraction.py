"""Run with python -m pytest /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_math500_answer_extraction.py."""

from pathlib import Path

import pytest
from lm_eval.tasks import TaskManager


@pytest.fixture(scope="module")
def math500_config():
    config_dir = Path(__file__).resolve().parents[1] / "tse" / "configs"
    manager = TaskManager(include_path=str(config_dir))
    return manager._get_config("hendrycks_math500_answer_extracted")


@pytest.mark.parametrize(
    ("response", "target", "expected_score"),
    [
        ("There are 9 divisors.<br>Final answer: 9 Iterate", "9", 1),
        ("**Answer:** 4.", "4", 1),
        (r"Final answer: \[\frac{3}{2}\]", r"\frac{3}{2}", 1),
        (r"We get \boxed{\sqrt{13}}.", r"\sqrt{13}", 1),
        (r"We get \boxed{9}. Final answer: 8.", "9", 0),
        ("Final answer: 9 or 10", "9", 0),
    ],
)
def test_math500_task_extracts_before_exact_match(
    math500_config, response, target, expected_score
):
    doc = {"solution": r"\boxed{" + target + "}"}
    answer_filter = math500_config["filter_list"][0]
    assert answer_filter["name"] == "final_answer"
    extract = answer_filter["filter"][0]["filter_fn"]
    score = math500_config["process_results"]

    assert score(doc, extract([[response]], [doc])) == {"exact_match": expected_score}
