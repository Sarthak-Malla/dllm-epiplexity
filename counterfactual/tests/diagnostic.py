"""Run python -m counterfactual.tests.diagnostic on CPU. Add --inputs to verify cached tasks."""
from ..decoding.canvas import active, EOS
from ..decoding.disagreement import classify
from ..decoding.branches import diagnose
from ..tasks.registry import adapter
from ..decoding.canvas import MASK
import sys
import torch

assert classify({0:1},{0:1}) == "D0"
assert classify({0:1},{1:1}) == "D1"
assert classify({0:1},{0:2}) == "D2"
assert classify({0:1,2:1},{0:2,1:1}) == "D3"
assert active([1,EOS]+[MASK]*14) == []
assert active([MASK,EOS]+[1]*14) == [0]


def fake(model, state, slots):
    scores = []
    for k in slots:
        p = .99-.02*(k%16)
        if model == "A" and k%16 == 6:
            p = .998
        flip = (model == "A" and slots[0]%16 == 0 and k%16 in (3,6)) or (k%16==3 and state[k+3]==2)
        scores.append([0.,1-p,p] if flip else [0.,p,1-p])
    return torch.tensor(scores,device="cpu")


log = diagnose(fake,64,0)
assert log["base"] == [1]*64 and len(log["trials"]) == 4
for q,t in enumerate(log["trials"]):
    assert t["quarter"] == q and t["gamma"] > 0
    assert t["outputs"]["context"][16*q+3] == 2
    assert t["outputs"]["context"].count(2) == 2
    assert t["outputs"]["position"] == log["base"]
    assert all(MASK not in s for s in t["outputs"].values())
assert not diagnose(lambda _,s,k: fake("B",s,k),16,5)["trials"]
print("Synthetic branch, classification, EOS and no-op checks passed")
if "--inputs" in sys.argv:
    import json
    from ..experiments.models import tokenizer, ROOT
    from ..tasks.gsm8k import dataset
    tok, gsm = tokenizer(), dataset()
    archived = ROOT.parents[1]/"tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/ifeval/b/run-491021"
    with next(archived.glob("*/samples*.jsonl")).open() as stream:
        records = {r["doc"]["key"]:r for r in map(json.loads,stream)}
    for task in ("gsm8k","ifeval"):
        prepare = adapter(task)
        lengths, matches = [], 0
        for n in range(64):
            text, score, key = prepare(n)
            lengths.append(len(tok.encode(text)))
            if task == "ifeval":
                r = records[key]
                assert r["arguments"]["gen_args_0"]["arg_0"] == text
                matches += score(r["resps"][0][0]) == r["prompt_level_strict_acc"]
            else:
                matches += score(gsm[key]["answer"])
        print(task, max(lengths), matches, "of 64",flush=True)
        assert matches == 64

from ..analysis.compare import compare

log["base_grade"] = 0
for trial in log["trials"]:
    trial["grades"] = {k:int(v.count(2)==2) for k,v in trial["outputs"].items()}
summary = compare([log])
assert summary["paired"]["context vs position / all"]["fixes"] == 4
assert summary["reference"]["all"]["steps"] == 16
print("Comparison checks passed")

from ..decoding.branches import standalone

for model in ("A", "B"):
    state, calls = standalone(lambda s,k: fake(model,s,k),64)
    reference = diagnose(lambda m,s,k: fake(model,s,k),64,0)
    assert state == reference["base"] and calls == len(reference["frames"])
