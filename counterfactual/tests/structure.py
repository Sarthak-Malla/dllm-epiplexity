"""Run python -m counterfactual.tests.structure on CPU."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from ..analysis.runs import start, finish
from ..analysis.structure import report
from ..decoding.structure import run, arithmetic
from ..decoding.canvas import EOS
from ..tasks.structure import COHORT, OLD, SHARDS, OPENINGS, fingerprint, grade


class Tokens:
    def decode(self,ids,**kwargs):
        return "".join({1:"x",2:"2 + 3",3:"y"}[v] for v in ids)


def predict(context,state,slots):
    p = torch.zeros(len(slots),4)
    for j,i in enumerate(slots):
        p[j,3 if context!="base" else (2 if i==19 else 1)] = 1-j*.01
    return p


def fixture(result):
    result.update(seconds=1.,lengths=dict(base=8,correct=14,incorrect=14,call=11))
    return result


class Structure(unittest.TestCase):
    def test_timing(self):
        r = arithmetic(predict,dict(task="gsm8k",answer="5"),Tokens())
        self.assertEqual(r["location"]["block"],2)
        trace = r["arms"]["late_correct"]["trace"]
        self.assertEqual(trace[:4],r["arms"]["base"]["trace"][:4])
        self.assertEqual([v[0] for v in trace[4:9]],["correct"]*4+["base"])
        self.assertEqual(r["arms"]["correct_4"]["trace"][4][0],"base")
        with patch("counterfactual.tasks.arithmetic.locate",return_value=None):
            r = arithmetic(predict,dict(task="gsm8k",answer="5"),Tokens())
            self.assertEqual(r["arms"]["base"],r["arms"]["late_correct"])

    def test_grading(self):
        r = dict(test_list=["assert f(1)==2","assert f(2)==3"])
        self.assertEqual(grade(OPENINGS["fixed"]+"def f(x): return x+1\n```",r),(1,1))
        self.assertEqual(grade("def f(x): return x",r),(1,0))
        self.assertEqual(grade("def f(",r),(0,0))
        with patch("counterfactual.decoding.structure.grade",return_value=(1,1)) as grader:
            v = run(predict,"fixed",r,Tokens())
            self.assertTrue(grader.call_args.args[0].startswith(OPENINGS["fixed"]))
            self.assertEqual(v["arms"]["call"]["trace"][4][0],"base")

    def test_eos(self):
        def stop(context,state,slots):
            p = torch.zeros(len(slots),EOS+1)
            p[:,1] = .9
            if 0 in slots:
                p[0,EOS] = 1.
            return p
        r = arithmetic(stop,dict(task="gsm8k",answer="5"),Tokens())
        self.assertIsNone(r["location"])
        self.assertEqual(len(r["arms"]["late_correct"]["trace"]),1)

    @unittest.skipUnless(COHORT.exists() and OLD.exists(),"Requires local inputs")
    def test_coverage(self):
        data = dict(gsm8k=json.loads(OLD.read_text())["gsm8k"],mbpp=json.loads(COHORT.read_text()))
        math = fixture(arithmetic(predict,data["gsm8k"][0],Tokens()))
        with patch("counterfactual.decoding.structure.grade",return_value=(1,1)):
            code = {o:fixture(run(predict,o,{},Tokens())) for o in OPENINGS}
        with TemporaryDirectory() as tmp, patch("counterfactual.analysis.structure.RESULTS",Path(tmp)):
            for first,count in SHARDS.items():
                folder = Path(tmp)/"E12"/f"job-{first}-r0"
                start(folder,"structure",first,count)
                for task,r in (("gsm8k",math),("mbpp",code)):
                    path = folder/f"{task}.jsonl"
                    with path.open("w") as out:
                        for i in range(first,first+count):
                            print(json.dumps(dict(r,index=i,doc=data[task][i]["doc"],source=fingerprint())),file=out)
                finish(folder,0)
                if first==0:
                    self.assertEqual(report("first",None)["gsm8k"]["eligible"],4)
                    with self.assertRaises(ValueError):
                        report("full",None)
            result = report("full",None)
            self.assertEqual(result["mbpp"]["arms"]["fixed_correct"]["grade"],64)
            self.assertEqual(result["mbpp"]["paired"]["fixed_correct_vs_fixed_call_grade"]["holm_p"],1.)
            path.write_text("")
            with self.assertRaises(ValueError):
                report("full",None)


if __name__=="__main__":
    unittest.main()
