"""Run python -m counterfactual.tests.response on CPU. No pretrained weights required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from ..decoding.response import (Pair, ARMS, VARIANTS, Bridge, apply_write, budget, charge,
                                 schedule, generate)
from ..experiments.bridge import context, probe, collect, prepare, block_loss
from ..experiments.dream import dream_classes
from ..tasks.feedback import synthetic, SIZES, SPLITS, COHORT, SHARDS, fingerprint
from ..analysis.runs import save, digest, start, finish
from ..analysis.feedback import report, validate
from ..experiments.feedback import payload, restore, measure
from ..experiments.bridge import train


class Tokens:
    mask_token_id = 126
    eos_token_id = 127
    all_special_ids = [126,127]
    byte_decoder = {chr(j):j for j in range(128)}

    def get_added_vocab(self):
        return {}

    def convert_ids_to_tokens(self, ids):
        return [chr(j) for j in ids]

    def encode(self,text,**kwargs):
        return list(text.encode("ascii"))

    def decode(self,ids,**kwargs):
        return bytes(ids).decode("ascii")

    def apply_chat_template(self,rows,**kwargs):
        return self.encode("user "+rows[0]["content"]+"\nassistant ")

    def convert_tokens_to_ids(self,text):
        return 127


def tiny():
    from models.modeling_llada import LLaDAConfig, LLaDAModel, LLaDAModelLM, create_model_config_from_pretrained_config
    dc,dm,_ = dream_classes()
    torch.manual_seed(100)
    config = LLaDAConfig(d_model=16,n_layers=25,n_heads=2,n_kv_heads=2,mlp_hidden_size=32,
                         vocab_size=128,embedding_size=128,init_device="cpu",rope=True,
                         activation_type="silu",block_type="llama",weight_tying=False,max_sequence_length=512)
    b = LLaDAModelLM(config,model=LLaDAModel(create_model_config_from_pretrained_config(config)))
    d = dm(dc(vocab_size=128,hidden_size=16,intermediate_size=32,num_attention_heads=2,
              num_hidden_layers=2,num_key_value_heads=2,mask_token_id=126,pad_token_id=127,
              eos_token_id=127,max_position_embeddings=512))
    return Pair(b.eval().requires_grad_(False),d.eval().requires_grad_(False),Tokens(),Tokens())


class Feedback(unittest.TestCase):
    def test_charges(self):
        for size in (128,256,512):
            for nb in (32,85,420):
                plan = budget(size,nb,nb+10)
                for arm,s in plan["steps"].items():
                    counts = [cs for _,cs in schedule(size,s)]
                    self.assertTrue(all(sum(cs)==16 and min(cs)>0 for cs in counts))
                    self.assertEqual(sum(map(len,counts)),s)
                    reads = plan["reads"] if arm=="live" else 0
                    self.assertLessEqual(charge(plan,arm,s,reads),plan["cap"])

    def test_clipping(self):
        h = torch.ones(1,5,7)
        write = torch.eye(3)
        self.assertTrue(torch.equal(apply_write(h,write,None),h))
        out = apply_write(h,write,torch.ones(3,7)*4)
        self.assertTrue(torch.equal(h[:,3:],out[:,3:]))
        self.assertLessEqual(float((out-h).norm(dim=2).max()),.020001*7**.5)

    def test_training_restore(self):
        pair = tiny()
        with patch.dict(SPLITS,fit=8,gate=1,holdout=2):
            result = train(pair,4)
        self.assertEqual(set(result["variants"]),set(VARIANTS))
        with TemporaryDirectory() as folder:
            path = Path(folder)/"bridge.pt"
            torch.save(payload(pair),path)
            old = pair.bridges
            restore(pair,path)
            result = measure(pair,synthetic("fit")[0],0,32)
            self.assertEqual(set(result["arms"]),set(ARMS))
            for key in VARIANTS:
                torch.testing.assert_close(pair.bridges[key].up.weight,old[key].up.weight)

    def test_vendored_heads(self):
        pair = tiny()
        stats = probe(pair)
        self.assertEqual(stats["dream"]["same_top"],16)
        self.assertEqual(stats["llada"]["same_top"],16)
        records = [collect(pair,r,i) for i,r in enumerate(synthetic("fit")[:10])]
        pair.maps = prepare(records[:-2],records[-2:],rank=4)
        pair.bridges = {name:Bridge(16,4) for name in VARIANTS}
        item = records[-1]
        bridge = pair.bridges["live"]
        loss = block_loss(item,bridge,item["residual"])
        loss.backward()
        self.assertGreater(float(bridge.up.weight.grad.norm()),0)
        self.assertFalse(any(p.grad is not None for p in pair.b.parameters()))
        self.assertFalse(pair.b.get_output_embeddings()._forward_pre_hooks)
        self.assertFalse(pair.b.model.transformer.blocks[23]._forward_hooks)
        with torch.no_grad():
            bridge.up.weight.normal_()
            # Avoid random termination for this controlled exercise.
            for model in (pair.b,pair.d):
                model.get_output_embeddings().weight[127].zero_()
        c = context(pair,synthetic("gate")[0],64)
        null,channel = generate(c,"null")
        for arm in ARMS:
            rec,ch = generate(c,arm,alternative=channel.messages,bank=item["residual"])
            self.assertEqual(rec["calls"],c.plan["steps"].get(arm,c.plan["steps"]["live"]))
            if ch is not None:
                self.assertEqual(rec["output"][:16],null["output"][:16])
                self.assertEqual([e["start"] for e in rec["events"]],[16,48])
                self.assertEqual(rec["reads"],3)
                if arm in ("live","early","late","null"):
                    self.assertEqual(list(ch.inputs),dict(live=[16,48],early=[16],late=[48],null=[])[arm])


class Coverage(unittest.TestCase):
    def test_join(self):
        if not COHORT.exists():
            self.skipTest("Build the local frozen cohort for this integration test")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"E15"
            fit = root/"job-9-r0"
            start(fit,"feedback-fit",0,SPLITS["fit"])
            setup = dict(cohort=fingerprint(),dream="d",llada="b",torch="test")
            save(fit/"setup.json",setup)
            (fit/"bridge.pt").write_bytes(b"fixture")
            sha = digest(fit/"bridge.pt")
            loss = [1.]*SPLITS["holdout"]
            stats = dict(heldout=loss,null=loss,shuffled=loss,gate=dict(counts={"0":SPLITS["gate"]}))
            fit_result = dict(bridge=sha,probe=dict(different=1,repeat=0),variants={k:stats for k in VARIANTS})
            (fit/"fit.jsonl").write_text(json.dumps(fit_result)+"\n")
            finish(fit,0)
            data = json.loads(COHORT.read_text())
            for first,count in SHARDS.items():
                f = root/f"job-{10+first}-r0"
                start(f,"feedback-eval",first,count)
                save(f/"setup.json",dict(setup,fit=fit.name,bridge=sha))
                for task,size in SIZES.items():
                    plan = budget(size,50,60)
                    arms = {}
                    for arm in ARMS:
                        ch = int(arm not in ("llada","dream"))
                        k = next(schedule(size,plan["steps"].get(arm,plan["steps"]["live"])))[1][0]
                        output = [151643 if arm=="dream" else 126081]*k + [151666 if arm=="dream" else 126336]*(size-k)
                        arms[arm] = dict(grade=0,output=output,commits=[list(range(k))],reads=ch,calls=1,
                                         seconds=1,events=[],answer="",estimated=charge(plan,arm,1,ch))
                    with (f/f"{task}.jsonl").open("w") as out:
                        for i in range(first,first+count):
                            row = dict(task=task,doc=data[task][i]["doc"],index=i,nb=50,nd=60,control_reads=1,budget=plan,arms=arms)
                            out.write(json.dumps(row)+"\n")
                finish(f,0)
                if not first:
                    self.assertFalse(report(root,"first",fit.name)["development_screen"])
                    with self.assertRaises(ValueError):
                        report(root,"full",fit.name)
            result = report(root,"full",fit.name)
            self.assertEqual(result["tasks"]["ifeval"]["prompts"],128)
            record = json.loads((f/"manifest.json").read_text())
            save(f/"setup.json",dict(setup,fit=fit.name,bridge="changed"))
            with self.assertRaisesRegex(ValueError,"Changed E15 artifacts"):
                validate(f,record)
            record["outputs"]["setup.json"] = digest(f/"setup.json")
            with self.assertRaisesRegex(ValueError,"frozen fit"):
                validate(f,record)


if __name__=="__main__":
    unittest.main()
