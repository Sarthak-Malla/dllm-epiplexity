"""Matched task inputs for python -m counterfactual.experiments.sensitivity --check."""
from functools import partial
from . import validation
from .registry import SIZES, landscape_adapter

COUNTS = dict(gsm8k=96,humaneval=96,math_integer=90,mbpp=90)
SHARDS = {0:4, **{i:min(16,96-i) for i in range(4,96,16)}}


def indices(first,task):
    return range(first,min(first+SHARDS[first],COUNTS[task]))


def adapter(task):
    if task in validation.TASKS:
        return validation.SIZE,partial(validation.prepare,task)
    if task not in COUNTS:
        raise ValueError(task)
    return SIZES[task],landscape_adapter(task)
