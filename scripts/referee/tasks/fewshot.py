"""Few-shot examples for the gsm8k_fresh_p1 to p3 tasks.

Same example sets as scripts/agreement in the dllm-crosscheck worktree. Set 1 is
the prompt of runs 437570 and 437571. Check with
    python -m pytest scripts/tests/test_referee.py --noconftest
"""

from pathlib import Path

import lm_eval
import yaml

SHOTS = {1: (0, 1, 2, 3, 4), 2: (2, 3, 4, 5, 6), 3: (4, 5, 6, 7, 0)}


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
