"""Few-shot examples for the gsm8k_vote_p1 to p4 tasks.

Each variant shows five of lm-eval's eight standard GSM8K examples. Variant 1 is
the original prompt. Run the tests with
    python -m pytest scripts/tests/test_agreement.py
"""

from pathlib import Path

import lm_eval
import yaml

SHOTS = {1: (0, 1, 2, 3, 4), 2: (2, 3, 4, 5, 6), 3: (4, 5, 6, 7, 0), 4: (6, 7, 0, 1, 2)}


def pick(variant: int) -> list[dict]:
    path = Path(lm_eval.__file__).parent / "tasks" / "gsm8k" / "gsm8k-cot.yaml"
    pool = yaml.safe_load(path.read_text())["fewshot_config"]["samples"]
    return [pool[i] for i in SHOTS[variant]]


def p1():
    return pick(1)


def p2():
    return pick(2)


def p3():
    return pick(3)


def p4():
    return pick(4)
