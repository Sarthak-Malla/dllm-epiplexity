"""Run the tie_gsm8k task with python -m dllm.pipelines.tie.eval."""

import random
import re
from fractions import Fraction

from lm_eval.api.task import ConfigurableTask

TASK_NAME = "tie_gsm8k"
PROMPT = (
    "Solve the following math problem step by step. Write your reasoning before "
    "the Answer: line. Put only the final number after Answer:, without units or "
    "additional explanation.\n\n{question}"
)
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_ANSWER = re.compile(
    rf"\s*(?P<prefix>\$[+-]?|[+-]?\$?)(?P<amount>(?:{_NUMBER}(?:\.[0-9]+)?|\.[0-9]+)"
    rf"(?:\s*/\s*{_NUMBER})?)\.?\s*"
)


def prompt_for(doc):
    return PROMPT.format(question=doc["question"])


def reference_for(doc):
    return doc["answer"].rsplit("####", 1)[1].strip()


def parse_answer(text):
    text = text.replace("−", "-")
    match = _ANSWER.fullmatch(text)
    if match is None:
        return None
    parts = match["amount"].replace(",", "").split("/")
    value = Fraction(parts[0].strip())
    if len(parts) == 2:
        divisor = int(parts[1])
        if divisor == 0:
            return None
        value /= divisor
    return -value if "-" in match["prefix"] else value


def score_answer(doc, results):
    prediction = parse_answer(results[0])
    target = parse_answer(reference_for(doc))
    if target is None:
        raise ValueError(f"Invalid GSM8K reference: {reference_for(doc)!r}")
    return {
        "exact_match": int(prediction == target),
        "parse_failure": int(prediction is None),
    }


def _pilot_docs(dataset):
    indices = random.Random(0).sample(range(len(dataset)), 32)
    return dataset.select(indices).add_column("train_index", indices)


def make_task(*, pilot=False):
    config = {
        "task": TASK_NAME,
        "dataset_path": "openai/gsm8k",
        "dataset_name": "main",
        "test_split": "train" if pilot else "test",
        "output_type": "generate_until",
        "doc_to_text": prompt_for,
        "doc_to_target": reference_for,
        "process_results": score_answer,
        "num_fewshot": 0,
        "generation_kwargs": {"until": [], "do_sample": False},
        "metric_list": [
            {"metric": "exact_match", "aggregation": "mean", "higher_is_better": True},
            {"metric": "parse_failure", "aggregation": "mean", "higher_is_better": False},
        ],
        "metadata": {"version": 1},
    }
    if pilot:
        config["process_docs"] = _pilot_docs
    return ConfigurableTask(config=config)
