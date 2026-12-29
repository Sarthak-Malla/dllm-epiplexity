"""Run python -m counterfactual.tests.transfer on CPU."""
import unittest
import torch
from ..decoding.transfer import run,POINTS,MODELS
from ..analysis.transfer import summarize


class Tokens:
    all_special_ids = [0,9]

    def __init__(self,offset):
        self.offset = offset

    def encode(self,text,**kwargs):
        return [int(c)+self.offset for c in text]

    def decode(self,ids,**kwargs):
        return "".join(str(i-self.offset) for i in ids)


def model(offset,token):
    def predict(ids,state,slots):
        p = torch.zeros(len(slots),10)
        p[:,token] = 1.
        return p
    return Tokens(offset),[1],predict,9,{0}


class Transfer(unittest.TestCase):
    def test_transfer(self):
        models = dict(llada=model(0,1),dream=model(2,4))
        for receiver in MODELS:
            arms = run(receiver,models,144)
            self.assertEqual(len(arms),7)
            for p in POINTS:
                cross = arms[f"cross_{p}"]
                self.assertEqual(cross["inserted"],[2 if receiver=="llada" else 3]*16)
                self.assertEqual(cross["calls"],40)
                self.assertEqual(arms[f"self_{p}"]["output"],arms["native"]["output"])
            for arm in arms.values():
                arm["grade"] = 1
            self.assertEqual(summarize([{receiver:arms}],receiver)["cross_64"]["both_used"],1)

    def test_stops(self):
        models = dict(llada=model(0,1),dream=model(2,0))
        self.assertEqual(run("dream",models,144)["cross_16"]["status"],"finished")
        self.assertEqual(run("llada",models,144)["cross_16"]["status"],"terminal")


if __name__=="__main__":
    unittest.main()
