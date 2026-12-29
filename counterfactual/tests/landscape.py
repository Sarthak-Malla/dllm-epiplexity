"""CPU checks: python -m counterfactual.tests.landscape [--inputs]."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
import torch

from ..analysis.incremental import incremental, predict
import numpy as np
from ..analysis.landscape import effects, summarize, validate, ARMS
from ..analysis.runs import TASKS, RESULTS, digest
from ..decoding.landscape import alternatives
from ..decoding.branches import diagnose
from ..tasks.registry import SIZES, landscape_adapter


def run(size, disagree):
    def fake(m,state,slots):
        p = torch.tensor([[.01,.99-k%16*.01,.01+k%16*.01] for k in slots])
        return (p[:,[0,2,1]] if disagree and m=="A" else p)
    return diagnose(fake,size,909000,policy=alternatives)


def test():
    left, right = run(64,False), run(64,True)
    assert left["trials"] == right["trials"] and len(left["trials"]) == 4
    assert all(f["kind"]=="D0" for f in left["frames"])
    assert all(f["kind"]!="D0" for f in right["frames"])
    for t in left["trials"]:
        assert all(output == left["base"] for output in t["outputs"].values())
        assert len(t["actions"]["delay"])==3 and len(t["actions"]["swap"])==4
    assert effects([(0,1),(0,1),(1,-1)])["net_pp"]==0
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        manifest = dict(first=0,count=4,outputs={})
        for task in TASKS:
            row = run(SIZES[task],False)
            row.update(base_grade=0,a_grade=1,standalone_a=row["base"],seconds=1,task=task)
            for t in row["trials"]:
                t["grades"] = dict.fromkeys(ARMS,1)
            path = folder/f"{task}.jsonl"
            path.write_text("".join(json.dumps(dict(row,index=i))+"\n" for i in range(4)))
            manifest["outputs"][path.name] = digest(path)
        batch = validate(folder,manifest)["gsm8k"]
        table = summarize(batch)
        assert incremental(batch)["status"].startswith("insufficient")
        ids = np.repeat(np.arange(12),2)
        labels = np.ones(len(ids))
        labels[ids%4==0] = -1
        assert np.allclose(predict(ids[:,None],labels,ids)[ids%4==0],1)
        mixed = [dict(batch[0],index=i,base_grade=i%2,
                      trials=[dict(t,grades={"delay":1-i%2}) for t in batch[0]["trials"]])
                 for i in range(12)]
        assert incremental(mixed)["status"]=="exploratory"
        assert table["effects"]["delay/agreement"]["fixes"]==16
        path.write_text("")
        try:
            validate(folder,manifest)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed file accepted")
    print("CPU sampling, continuation, prompt weighting and coverage checks passed")


def inputs():
    from ..experiments.models import tokenizer
    from ..analysis.complement import references
    tok = tokenizer()
    old = references(RESULTS,json.loads((RESULTS/"E07/job-500992-r0/reference.json").read_text()))
    for task in TASKS:
        prepare = landscape_adapter(task)
        docs, hashes = set(),set()
        for i in range(96):
            text, _, doc = prepare(i)
            assert len(tok.encode(text))+SIZES[task]<=4096
            docs.add(doc)
            hashes.add(hashlib.sha256(text.encode()).hexdigest())
        assert len(docs)==len(hashes)==96
        assert docs.isdisjoint(r["doc"] for r in old[task])
        assert hashes.isdisjoint(r["prompt_hash"] for r in old[task])
        print(task, len(docs), "unique fresh inputs")


if __name__ == "__main__":
    test()
    if "--inputs" in sys.argv:
        inputs()
