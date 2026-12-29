"""CPU-only fixtures: python -m counterfactual.tests.exposure."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ..analysis.exposure import check_row, downstream, paired_clusters, report
from ..analysis.runs import start, finish
from ..decoding.exposure import decode, ARMS
from ..decoding.canvas import MASK
from ..tasks.exposure import TASKS, SIZES, SHARDS, COHORT, fingerprint, math_item, grade


def synthetic(size):
    def predict(context,state,slots):
        # Only the note can set the first token to 2. Later positions depend on it.
        value = 2 if (context=="correct" or state[0]==2) else 1
        p = torch.zeros(len(slots),3)
        p[:,value] = torch.tensor([.98-.01*(k%16) for k in slots])
        p[:,0]=1-p[:,value]
        return p
    r = decode(predict,size)
    r.update(lengths=dict(base=8,correct=14,incorrect=14,unrelated=14),seconds=1.)
    for a in r["arms"].values():
        a["grade"]=int(a["output"][-1]==2)
    return json.loads(json.dumps(r))


class Exposure(unittest.TestCase):
    def test_switch(self):
        r = synthetic(64)
        check_row(r,64)
        for name,(kind,n) in ARMS.items():
            a = r["arms"][name]
            if n!="always":
                self.assertTrue(all(ctx=="base" for ctx,_ in a["trace"][n:]))
            self.assertEqual(a["grade"],int(kind=="correct"))
        a = r["arms"]["correct_4"]
        self.assertTrue(downstream(a,r["arms"]["base"],4))
        self.assertFalse(downstream(a,a,4))
        self.assertIsNone(downstream(a,a,16))
        a["trace"][4][0]="correct"
        with self.assertRaises(ValueError):
            check_row(r,64)

    def test_math_and_pairs(self):
        row = dict(question="How many?",answer="<<2*3=6>> <<6+3=9>> <<9+1=10>> #### 10")
        r = math_item(1,row)
        self.assertTrue(grade(r,r"\boxed{10.00}"))
        self.assertIsNone(math_item(1,dict(row,answer=row["answer"].replace("#### 10","#### 6"))))
        self.assertEqual(paired_clusters([(1,1),(1,1),(2,1),(2,1)])["p"],.5)
        self.assertEqual(paired_clusters([(1,1),(1,-1)])["p"],1.)

    @unittest.skipUnless(COHORT.exists(),"Build the local E11 cohort to test manifests")
    def test_recording(self):
        data = json.loads(COHORT.read_text())
        with TemporaryDirectory() as d, patch("counterfactual.analysis.exposure.RESULTS",Path(d)):
            fixtures = {t:synthetic(SIZES[t]) for t in TASKS}
            for first,count in SHARDS.items():
                folder = Path(d)/"E11"/f"job-{first}-r0"
                start(folder,"exposure",first,count)
                for task,r in fixtures.items():
                    path = folder/f"{task}.jsonl"
                    with path.open("w") as out:
                        for i in range(first,first+count):
                            r.update(index=i,doc=data[task][i]["doc"],task=task,source=fingerprint())
                            print(json.dumps(r),file=out)
                finish(folder,0)
                if first==0:
                    self.assertEqual(report("first",None)["tasks"]["mbpp"]["arms"]["correct_4"]["correct"],4)
                    with self.assertRaises(ValueError):
                        report("full",None)
            for table in report("full",None)["tasks"].values():
                primary = table["paired"]["correct_4_vs_base"]
                self.assertEqual(primary["clusters"],32)
                self.assertEqual(primary["fixes"],64)
                self.assertEqual(primary["holm_p"],8*2**-31)
                self.assertEqual(table["paired"]["correct_4_vs_correct_always"]["holm_p"],1.)
            path.write_text("")
            with self.assertRaises(ValueError):
                report("full",None)


if __name__=="__main__":
    unittest.main()
