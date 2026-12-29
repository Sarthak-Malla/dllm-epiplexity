"""Run python -m counterfactual.tests.timing on CPU. Add --inputs to audit frozen states."""
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import torch

from ..analysis.landscape import load
from ..analysis.runs import digest, save, TASKS
from ..analysis.timing import validate, summarize, check_row
from ..decoding.canvas import MASK, active, put
from ..decoding.timing import initial, integer_keys, replay


def source():
    frames = [dict(B={str(i):1 for i in range(s,s+4)}) for s in range(0,32,4)]
    frames[0]["i"]=0
    delay = {"1":1,"2":1,"3":1}
    trial = dict(step=0,quarter=0,actions=dict(delay=delay,swap={**delay,"4":1}),
                 outputs=dict(delay=[1]*32,swap=[1]*32), grades=dict(delay=0,swap=0))
    return dict(index=0,task="gsm8k",doc=500,prompt_hash="test",frames=frames,
                trials=[trial],base=[1]*32,base_grade=0)


def fake(src, change=False):
    def predict(state,slots):
        return torch.tensor([[.01,.01,.98] if change and k==0 and state[1]==1
                             else [.01,.98-.01*(k%16),.01+.01*(k%16)] for k in slots])
    out = replay(src,predict,lambda state:state[0]==2)
    out.update({k:src[k] for k in ("task","doc","index","prompt_hash")})
    out["seconds"]=1
    return json.loads(json.dumps(out))


class Timing(unittest.TestCase):
    def test_isolation(self):
        src = source()
        row = fake(src,True)
        check_row(row,src)
        arms = row["trials"][0]["arms"]
        original, refreshed = arms["forced"],arms["refresh"]
        self.assertEqual(original["trace"][0]["node"],refreshed["trace"][0]["node"])
        self.assertEqual(original["trace"][0]["action"]["0"],1)
        self.assertEqual(refreshed["trace"][0]["action"]["0"],2)
        self.assertNotEqual(arms["other"]["target"],0)
        self.assertEqual(arms["free"]["grade"],1)
        table = summarize([(row,src)])
        self.assertEqual(table["effects"]["refresh_vs_forced"]["fixes"],1)
        self.assertEqual(table["propagation"]["forced/same"]["rejoin"],{2:1})
        original["trace"][0]["action"]["0"]=2
        with self.assertRaises(ValueError):
            check_row(row,src)

    def test_attempt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            save(folder/"reference.json",dict(inputs={},fingerprint="v"))
            data = {}
            m = dict(first=0,count=4,outputs={})
            for task in TASKS:
                path = folder/f"{task}.jsonl"
                data[task]=[dict(source(),index=i,doc=i,task=task) for i in range(4)]
                path.write_text("".join(json.dumps(fake(s))+"\n" for s in data[task]))
                m["outputs"][path.name]=digest(path)
            tables = validate(folder,m,(data,{},"v"))
            for task,batch in tables.items():
                result = summarize(list(zip(batch,data[task])))
                self.assertFalse(any(result["replay_mismatches"].values()))
                save(folder/"summary.json",result)
            path.write_text("")
            with self.assertRaises(ValueError):
                validate(folder,m,(data,{},"v"))


def audit():
    for task,batch in load("full",None)[0].items():
        count = 0
        for r in batch:
            state = [MASK]*len(r["base"])
            trials = {t["step"]:t for t in r["trials"]}
            for step,frame in enumerate(r["frames"]):
                if step in trials:
                    actions,_ = initial(frame,trials[step],910000+r["index"]*1000+step)
                    for action in actions.values():
                        assert len(active(put(state,action)))>=8-len(action)
                    count += 1
                state = put(state,integer_keys(frame["B"]))
            assert state==r["base"]
        print(task,count,"reconstructed states")


if __name__=="__main__":
    if "--inputs" in sys.argv:
        sys.argv.remove("--inputs")
        audit()
    unittest.main()
