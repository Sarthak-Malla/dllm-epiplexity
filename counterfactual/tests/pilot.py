"""Run python -m counterfactual.tests.pilot for a CPU-only deterministic branch check."""
import torch
from ..decoding.first import ARMS, experiment
from ..decoding.canvas import MASK
from ..tasks.gsm8k import extract


def mock(key, state):
    p = torch.zeros((len(state), 5), device="cpu")
    for i in range(len(state)):
        mass = 0.95 - i / 50
        token = 1
        if key == "A" and i in (3, 6):
            token = 2
            if i == 6:
                mass = 0.97
        if key == "B" and i == 3 and state[6] == 2:
            token = 2
        p[i, token] = mass
        p[i, 3-token] = 1-mass
    return p


x = experiment(mock, 100, 16)
assert x["i"] == 3 and x["j"] == 6 and x["gamma"] > 0
assert set(x["outputs"]) == set(ARMS)
assert all(MASK not in v for v in x["outputs"].values())
assert x["outputs"]["base"] == x["outputs"]["position"] == [1]*16
assert x["outputs"]["context"][3] == x["outputs"]["direct"][3] == 2
assert len(x["actions"]["delay"]) == 3
y = experiment(lambda _, s: mock("B", s), 0, 32)
assert y["step"] is None and y["calls"] == {"A": 6, "B": 8}
assert extract("2 cases. The answer is $1,234.") == "1234"
print("CPU branch, defer, no-op, influence and extraction tests passed")
