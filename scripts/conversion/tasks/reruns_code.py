"""Prompts and scoring for the MBPP and HumanEval reruns (used by lm-eval).

MBPP reruns show the original three examples in another order. HumanEval has no
examples, so its reruns change the instruction in the YAML files. Launch with
scripts/conversion/slurms/reruns.slurm.sh mbpp|humaneval.
"""

from lm_eval.tasks.humaneval.utils import build_predictions_instruct, pass_at_k  # noqa: F401
from lm_eval.tasks.mbpp.utils import build_predictions, list_fewshot_samples, pass_at_1  # noqa: F401

ORDERS = {1: (1, 2, 0), 2: (2, 0, 1), 3: (2, 1, 0)}


def pick(variant: int) -> list[dict]:
    pool = list_fewshot_samples()
    return [pool[i] for i in ORDERS[variant]]


def r1():
    return pick(1)


def r2():
    return pick(2)


def r3():
    return pick(3)
