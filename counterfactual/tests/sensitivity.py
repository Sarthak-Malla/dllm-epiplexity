"""Run python -m counterfactual.tests.sensitivity on CPU."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ..analysis.runs import start,finish
from ..analysis.sensitivity import check_config,report
from ..decoding.canvas import MASK
from ..decoding.sensitivity import ARMS,GRID,sweep
from ..decoding.validation import generate
from ..tasks.sensitivity import COUNTS,SHARDS,indices,adapter


def fake(state,slots):
    return torch.tensor([[.99-.01*(k%32),.01+.01*(k%32)] for k in slots])


def configs(size,index):
    out = []
    for block,k in GRID:
        cell = sweep(fake,size,index,block,k)
        for a in cell["arms"].values():
            a["grade"] = 1
        cell["seconds"] = 1
        out.append(cell)
    return out


class Sensitivity(unittest.TestCase):
    def test_grid(self):
        for c in configs(128,1):
            k = c["commits"]
            check_config(c,128,1,{})
            for arm,v in c["arms"].items():
                self.assertEqual(v["calls"],128//k)
                self.assertEqual(v["output"],[0]*128)
                if arm in ("fixed","entropy"):
                    self.assertEqual(v["edit"]["step"]*k,32)
            self.assertLess(c["forwards"],sum(a["calls"] for a in c["arms"].values()))
        c["arms"]["fixed"]["edit"]["token"]=1
        with self.assertRaises(ValueError):
            check_config(c,128,1,{})

    def test_single_and_original(self):
        def dependent(state,slots):
            p = fake(state,slots)
            if 33 in slots and state[32]!=MASK:
                p[slots.index(33)] = torch.tensor([.01,.99])
            return p
        arms = sweep(dependent,128,1,16,1)["arms"]
        self.assertEqual(arms["baseline"]["output"][32:34],[0,1])
        self.assertEqual(arms["fixed"]["output"][32:34],[0,0])
        self.assertEqual(arms["entropy"],arms["fixed"])
        old = generate(dependent,128,1,"baseline")
        self.assertEqual(sweep(dependent,128,1,16,4)["arms"]["baseline"],old)

    def test_coverage(self):
        for task,n in COUNTS.items():
            self.assertEqual([i for start in SHARDS for i in indices(start,task)],list(range(n)))

    def test_record(self):
        with TemporaryDirectory() as td, patch("counterfactual.analysis.sensitivity.RESULTS",Path(td)):
            folder = Path(td)/"E09i"/"job-1-r0"
            start(folder,"sensitivity",0,4)
            cache = {}
            for task in COUNTS:
                size,get = adapter(task)
                with (folder/f"{task}.jsonl").open("w") as stream:
                    for i in range(4):
                        if (size,i) not in cache:
                            cache[size,i]=configs(size,i)
                        text,_,doc = get(i)
                        record = dict(task=task,index=i,doc=doc,configs=cache[size,i],
                                      prompt_hash=hashlib.sha256(text.encode()).hexdigest())
                        print(json.dumps(record),file=stream)
            finish(folder,0)
            result = report("first",None)
            self.assertEqual(len(result["tasks"]["mbpp"]["grid"]),6)
            json.dumps(result)
            with self.assertRaises(ValueError):
                report("full",None)
            (folder/"gsm8k.jsonl").write_text("")
            with self.assertRaises(ValueError):
                report("first",None)


if __name__=="__main__":
    unittest.main()
