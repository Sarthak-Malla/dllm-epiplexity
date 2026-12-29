"""Run python -m counterfactual.tests.validation on CPU."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from ..analysis.influence import immediate
from ..analysis.validation import decision,report,TASKS,PRIMARY
from ..analysis.runs import start,finish
from ..decoding.validation import generate,ARMS
from ..tasks.validation import numeric,prepare,SIZE


class Validation(unittest.TestCase):
    def test_schedule(self):
        def fake(state,slots):
            return torch.tensor([[.98-.01*(k%16),.02+.01*(k%16)] for k in slots])
        for name in ARMS:
            r = generate(fake,64,0,name)
            self.assertEqual(r["output"],[0]*64)
            self.assertEqual(r["calls"],16)
            if name!="baseline":
                self.assertEqual(r["edit"]["token"],0)
                if name!="random":
                    self.assertEqual(r["edit"]["step"],4)
        self.assertEqual(r["edit"]["rank"],3)

    def test_grading(self):
        self.assertEqual(numeric(r"Answer \boxed{468.00}", "468"),1)
        self.assertEqual(numeric(r"\boxed{1,250}", "1250"),1)
        self.assertEqual(numeric(r"\boxed{1} \boxed{2}", "1"),0)
        self.assertEqual(numeric("Answer 42","42"),0)

    def test_influence(self):
        nodes = [dict(slots=[1],ids=[1],entropy=[1],confidence=[.5]),
                 dict(slots=[0,1],ids=[1,2],entropy=[1,2],confidence=[.5,.25])]
        self.assertEqual(immediate(nodes,dict(trace=[dict(node=0)]),dict(target=0,trace=[dict(node=1)])),
                         [(1,1,1,-.25)])

    def test_cross_task(self):
        s = {t:dict(paired={k:dict(p=.001,sparse=False,net_pp=1) for k in PRIMARY}) for t in TASKS}
        self.assertTrue(decision(s))
        s["mbpp"]["paired"][PRIMARY[0]].update(p=1.,sparse=True,net_pp=0)
        self.assertFalse(decision(s))

    def test_record(self):
        with TemporaryDirectory() as td, patch("counterfactual.analysis.validation.RESULTS",Path(td)):
            folder = Path(td)/"E09h"/"job-1-r0"
            start(folder,"validation",0,4)
            for task in TASKS:
                with (folder/f"{task}.jsonl").open("w") as stream:
                    for i in range(4):
                        text,_,doc = prepare(task,i)
                        result = dict(edit=None,calls=SIZE//4,seconds=1,output=[1]*SIZE,grade=0)
                        print(json.dumps(dict(index=i,task=task,doc=doc,arms=dict.fromkeys(ARMS,result),
                                              prompt_hash=hashlib.sha256(text.encode()).hexdigest())),file=stream)
            finish(folder,0)
            self.assertIsNone(report("first",None)["support_general_schedule"])
            with self.assertRaises(ValueError):
                report("full",None)


if __name__=="__main__":
    unittest.main()
