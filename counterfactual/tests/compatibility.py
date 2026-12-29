"""Run python -m counterfactual.tests.compatibility on CPU."""
import unittest
import torch
from ..decoding.compatibility import SCHEDULES, candidates, eligible, score, center, select
from ..decoding.canvas import MASK, EOS


class Compatibility(unittest.TestCase):
    def test_shared_prefix(self):
        out = {k:[0]*16+[k]*16 for k in SCHEDULES}
        out[8] = out[1]
        start,blocks = candidates(out)
        self.assertEqual(start,16)
        self.assertEqual([b[0] for b in blocks],[4,2,1])
        self.assertTrue(eligible(blocks))
        self.assertFalse(eligible([b[:8]+(1,)*8 for b in blocks]))
        out[2][20] = EOS
        self.assertIsNone(candidates(out))

    def test_additive_bias(self):
        x = torch.diag(torch.tensor([1.,4.,2.],dtype=torch.double))
        bias = torch.tensor([100.,2.,3.],dtype=torch.double)
        self.assertTrue(torch.allclose(center(x),center(x+bias+2*bias[:,None])))
        self.assertEqual(select(x),1)
        self.assertEqual(select(x+bias+2*bias[:,None]),1)
        self.assertEqual(select(x[:2,:2]),0)
        self.assertEqual(select(torch.ones(3,3)),0)

    def test_score(self):
        state = [7]*16+[MASK]*32
        blocks = [(i,)*8+(i+3,)*8 for i in range(3)]
        calls = []
        def predict(canvas,slots):
            self.assertEqual(canvas[:16],state[:16])
            self.assertEqual(canvas[32:],state[32:])
            self.assertTrue(all(canvas[i]==MASK for i in slots))
            v = canvas[16] if slots[0]==24 else canvas[24]
            calls.append(v)
            logits = torch.zeros(8,6)
            logits[:,(v+3)%6] = (1,5,2)[v%3]
            return logits.softmax(1)
        matrix = score(predict,state,blocks)
        self.assertEqual(calls,[0,1,2,3,4,5])
        self.assertEqual(select(matrix),1)
        self.assertEqual(state,[7]*16+[MASK]*32)
        with self.assertRaises(ValueError):
            score(predict,state,blocks[:2])


def synthetic(size,block,mode="eligible"):
    from ..decoding.compatibility import run
    def predict(model,state,slots):
        v = len(slots) if mode!="diversity" else 1
        p = torch.zeros(len(slots),17)
        p[:,v] = torch.linspace(.99,.75,len(slots))
        p[:,0] = 1-p[:,v]
        if (mode=="finished" and slots[0]==0) or (mode=="stop" and slots[0]==(block-1)*16):
            p = torch.zeros(len(slots),EOS+1)
            p[:,EOS] = 1.
        return p
    r = run(predict,size,block)
    r.update(block=block,seconds=1.,device_seconds={"A":.3,"B":.4},
             hardware={k:dict(device=k,resident_bytes=1,name="fixture") for k in "AB"},
             calls={k:sum(s["calls"] for s in r["costs"].values() if s["model"]==k) for k in "AB"},
             grades={k:int(mode=="eligible" and v!=r["outputs"]["native"]) for k,v in r["outputs"].items()})
    return r


class Pipeline(unittest.TestCase):
    def test_replay(self):
        from ..analysis.collaboration import check_row,cost
        for mode in ("eligible","diversity","finished","stop"):
            r = synthetic(192,3,mode)
            self.assertEqual(r["reason"],mode)
            check_row(r,192)
            if mode=="eligible":
                self.assertEqual(cost(r,"A")["calls"],48+34)
                self.assertEqual(cost(r,"B")["calls"],48+34)
                self.assertEqual(cost(r,"budget")["calls"],48+32)
                self.assertEqual(len(r["blocks"]),4)
            else:
                self.assertFalse(r["matrices"])
                self.assertEqual(r["choices"]["A"],0)
            r["choices"]["A"] = 99
            with self.assertRaises(ValueError):
                check_row(r,192)

    def test_matched_scoring(self):
        from ..decoding.compatibility import run
        inputs = {k:[] for k in "AB"}
        def predict(model,state,slots):
            if len(slots)==8:
                inputs[model].append((tuple(state),tuple(slots)))
            p = torch.zeros(len(slots),17)
            p[:,len(slots)] = torch.linspace(1,.8,len(slots))
            return p
        r = run(predict,64,3)
        self.assertEqual(r["reason"],"eligible")
        # First two B blocks, four proposals, then eight score queries.
        self.assertEqual(inputs["A"][:8],inputs["B"][6:14])

    def test_recording(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from ..analysis.runs import start,finish
        from ..analysis.collaboration import report
        from ..tasks.compatibility import COHORT, SIZES, SHARDS, fingerprint
        if not COHORT.exists():
            self.skipTest("Requires local E13 inputs")
        data = json.loads(COHORT.read_text())
        with TemporaryDirectory() as d,patch("counterfactual.analysis.collaboration.RESULTS",Path(d)):
            fixtures = {(t,b):synthetic(n,b) for t,n in SIZES.items() for b in (3,5,7,9)}
            for first,count in SHARDS.items():
                folder = Path(d)/"E13"/f"job-{first}-r0"
                start(folder,"compatibility",first,count)
                for t in SIZES:
                    path = folder/f"{t}.jsonl"
                    with path.open("w") as f:
                        for i in range(first,first+count):
                            row = data[t][i]
                            r = fixtures[t,row["block"]]
                            print(json.dumps(dict(r,index=i,task=t,doc=row["doc"],source=fingerprint())),file=f)
                finish(folder,0)
                if not first:
                    self.assertEqual(report("first",None)["tasks"]["mbpp"]["prompts"],4)
                    with self.assertRaises(ValueError):
                        report("full",None)
            full = report("full",None)
            for t,d in full["tasks"].items():
                self.assertEqual(d["prompts"],96)
                self.assertEqual(d["paired"]["A_vs_B"]["holm_p"],1.)
                self.assertEqual(d["correct"]["oracle"],96)
                self.assertEqual(d["reasons"],{"eligible":96})
            json.dumps(full)
            path.write_text("")
            with self.assertRaises(ValueError):
                report("full",None)


if __name__=="__main__":
    unittest.main()
