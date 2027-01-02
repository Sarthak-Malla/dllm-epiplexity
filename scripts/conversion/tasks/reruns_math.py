"""Prompts and scoring for the conv_math500_r1 to r3 reruns (used by lm-eval).

Each rerun shows the same five examples as the original run in another order.
Launch with scripts/conversion/slurms/reruns.slurm.sh math500.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "crosscheck" / "tasks"))
from math500_fewshot import examples, filter_answers, process_docs, process_results  # noqa: E402, F401

ORDERS = {1: (1, 2, 3, 4, 0), 2: (2, 3, 4, 0, 1), 3: (3, 4, 0, 1, 2)}


def pick(variant: int) -> list[dict]:
    pool = examples()
    return [pool[i] for i in ORDERS[variant]]


def r1():
    return pick(1)


def r2():
    return pick(2)


def r3():
    return pick(3)
