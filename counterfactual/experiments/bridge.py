"""Fit the E15 connector inside the feedback fit Slurm mode. CPU fixtures via counterfactual.tests.response."""
from collections import Counter
import random

import torch
import torch.nn.functional as F

from ..decoding.feedback import Prefix
from ..decoding.response import (RANK, VARIANTS, Bridge, Context, apply_write, features,
                                 generate, matched, pooled, project, run_head)
from ..tasks.feedback import SEED, synthetic, synthetic_grade, wrapped

TRAIN_SIZE = 128


def context(pair,row,size=TRAIN_SIZE):
    return Context(pair,row["question"],wrapped(row,pair.bt,pair.dt),size)


def inputs(pair,row):
    if not row["doc"].startswith("synthetic-"):
        raise ValueError("Never fit on task data")
    ids = pair.bt.encode(row["reference"],add_special_tokens=False)
    return ids + [pair.bt.eos_token_id]


@torch.no_grad()
def probe(pair):
    row = synthetic("fit")[2]
    c = context(pair,row)
    # Match the question, number of visible tokens and canvas length in both tokenizers.
    left = inputs(pair,row)[:16]
    reference = row["reference"]
    base,status = Prefix().advance(pair.bt,pair.dt,left,c.capacity)
    if status!="accepted":
        raise ValueError(status)
    for symbol in "123456789":
        changed = dict(row,reference=reference.replace("Entry 100","Entry "+symbol+"00",1))
        right = inputs(pair,changed)[:16]
        prev,status = Prefix().advance(pair.bt,pair.dt,right,c.capacity)
        if status=="accepted" and right!=left and len(prev.donor)==len(base.donor):
            break
    else:
        raise ValueError("No length-matched synthetic probe")
    report = {}
    for dream in (False,True):
        m,t = (pair.d,pair.dt) if dream else (pair.b,pair.bt)
        x = c.tensor([t.mask_token_id]*c.size,dream)
        start = x.shape[1]-c.size-int(dream)
        full = m(x,use_cache=False).logits[0,start:start+16].float()
        limited = run_head(m,x,start)
        report["dream" if dream else "llada"] = dict(
            max_abs=float((full-limited).abs().max()),
            same_top=int((full.argmax(-1)==limited.argmax(-1)).sum()))
        torch.testing.assert_close(limited,full,rtol=.02,atol=.25)
        if not dream:
            changed = run_head(m,x,start,lambda h:apply_write(
                h,c.write,h.new_zeros((len(c.write.T),h.shape[-1]),dtype=torch.float32)))
            torch.testing.assert_close(limited,changed,rtol=0,atol=0)
    def read(seq):
        pref,status = Prefix().advance(pair.bt,pair.dt,seq,c.capacity)
        if status!="accepted":
            raise ValueError(status)
        return c.read(pref)
    a = read(left)
    same = (a-read(left)).norm()
    other = (a-read(right)).norm()
    if not other>same+1e-6:
        raise ValueError("No measurable Dream response")
    report.update(repeat=float(same),different=float(other),matched_length=len(base.donor))
    return report


@torch.no_grad()
def collect(pair,row,index):
    c = context(pair,row)
    ids = inputs(pair,row)
    options = list(range(16,min(len(ids),c.size),32))
    point = options[(index//3)%len(options)]
    prefix = Prefix()
    history = []
    for j in [0,*range(16,point+1,32)]:
        if j:
            prefix,status = prefix.advance(pair.bt,pair.dt,ids[:j],c.capacity)
            if status!="accepted":
                raise ValueError(f"Synthetic prefix {row['doc']} {status}")
        seen = []
        def observe(h):
            seen.append(pooled(c.bread,h))
            return h
        state = ids[:j]+[pair.bt.mask_token_id]*(c.size-j)
        c.bforward(state,j,observe)
        history.append((j,len(prefix.donor),seen[0],c.read(prefix)))
    j,n,b,d = history[-1]
    prev_j,prev_n,pb,pd = history[-2]
    return dict(ctx=c,state=state,start=j,db=b-pb,dd=d-pd,static=history[0][3],
                previous=pb-history[-3][2] if len(history)>2 else None,
                progress=(j/c.size,n/c.capacity,(j-prev_j)/c.size,(n-prev_n)/c.capacity),
                cost=len(history)*(c.plan["b"]+c.plan["read"]),
                target=torch.tensor(ids[j:j+16],device=b.device))


def basis(matrix,rank):
    center = matrix.mean(0)
    _,s,v = torch.pca_lowrank(matrix-center,q=rank,niter=3,center=False)
    # Regularize small singular directions in the procedural corpus.
    return (center,v,(s/(len(matrix)-1)**.5).clamp_min(s[0]*.005/(len(matrix)-1)**.5+1e-7))


def ridge(x,y,strength):
    ident = torch.eye(x.shape[1],device=x.device)
    return torch.linalg.solve(x.T@x+strength*ident,x.T@y)


def design(item,maps):
    prev = item["previous"]
    return features(project(item["db"],maps["b"]),
                    None if prev is None else project(prev,maps["b"]),item["progress"])


def prepare(train,holdout,rank=RANK):
    maps = {name:basis(torch.cat([r[key] for r in train]),rank)
            for name,key in [("b","db"),("d","dd"),("static","static")]}
    for r in train+holdout:
        r["x"] = design(r,maps)
        r["raw"] = project(r["dd"],maps["d"])
        r["fixed"] = project(r["static"],maps["static"])
    def estimate(subset):
        return ridge(torch.cat([r["x"] for r in subset]),torch.cat([r["raw"] for r in subset]),10.)
    maps["ridge"] = estimate(train)
    folds = [estimate(train[1::2]),estimate(train[::2])]
    for group in (train,holdout):
        for i,r in enumerate(group):
            pred = folds[i%2] if group is train else maps["ridge"]
            r["residual"] = r["raw"]-r["x"]@pred
        for i,r in enumerate(group):
            r["shuffle"] = matched(group[(i+1)%len(group)]["residual"],r["residual"])
    return maps


def block_loss(r,bridge,msg):
    ctx = r["ctx"]
    def edit(h):
        return apply_write(h,ctx.write,bridge(msg))
    pred = ctx.bforward(r["state"],r["start"],edit)
    return F.cross_entropy(pred[:len(r["target"])],r["target"])


def warm_start(pair,training,holdout,variant,rank):
    width = training[0]["db"].shape[1]
    bridge = Bridge(width,rank).to(pair.b.device)
    optimizer = torch.optim.AdamW(bridge.parameters(),lr=.001)
    key = dict(live="residual",placebo="shuffle",static="fixed",raw="raw")[variant]
    rng = random.Random(SEED)
    order = list(training)
    rng.shuffle(order)
    losses = []
    for i,r in enumerate(order):
        optimizer.zero_grad(set_to_none=True)
        msg = r[key] if rng.random()>.1 else torch.zeros_like(r[key])
        loss = block_loss(r,bridge,msg)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(),1.,error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (i+1)%64==0:
            print(variant,"fit",i+1,flush=True)
    if not bridge.up.weight.detach().count_nonzero():
        raise ValueError("No learned write")
    bridge.eval().requires_grad_(False)
    pair.bridges[variant] = bridge
    with torch.no_grad():
        own,other,off = [],[],[]
        for i,r in enumerate(holdout):
            msg = r[key]
            wrong = matched(holdout[(i+1)%len(holdout)][key],msg)
            own.append(float(block_loss(r,bridge,msg)))
            other.append(float(block_loss(r,bridge,wrong)))
            off.append(float(block_loss(r,bridge,torch.zeros_like(msg))))
    return dict(training_loss=sum(losses)/len(losses),heldout=own,shuffled=other,null=off)


@torch.no_grad()
def calibrate(pair,variant):
    """One round of signed gate calibration with future messages recomputed in both arms."""
    rng = random.Random(SEED)
    rows = synthetic("gate")
    contrasts,xs,ys = [],[],[]
    counts = Counter()
    for i,row in enumerate(rows):
        ctx = context(pair,row)
        bank = pair.maps["bank"][i%len(pair.maps["bank"])]
        on,ch = generate(ctx,variant,bank=bank)
        counts["forward_estimate"] += on["estimated"]
        if not ch.inputs:
            counts["no_message"] += 1
            continue
        j = rng.choice(list(ch.inputs))
        off,_ = generate(ctx,variant,bank=bank,suppress=j)
        counts["forward_estimate"] += off["estimated"]
        if on["output"][:j]!=off["output"][:j]:
            raise RuntimeError("Pre-treatment prefix changed")
        diff = synthetic_grade(row,on["answer"])-synthetic_grade(row,off["answer"])
        contrasts.append([row["doc"],j,diff])
        signal = ch.inputs[j].mean(0)
        xs.append(torch.cat([signal,signal.new_ones(1)]))
        ys.append(diff)
        counts[str(diff)] += 1
    if xs:
        x = torch.stack(xs)
        pair.bridges[variant].calibration.copy_(ridge(x,x.new_tensor(ys),10.))
    return dict(counts=dict(counts),contrasts=contrasts)


def train(pair,rank=RANK):
    diagnostics = dict(probe=probe(pair))
    train_rows,dev = ([collect(pair,r,i) for i,r in enumerate(synthetic(split))]
                       for split in ("fit","holdout"))
    pair.maps = prepare(train_rows,dev,rank)
    candidates = {}
    for item in train_rows:
        candidates.setdefault(item["progress"][0],[]).append(item["residual"])
    pair.maps["bank"] = [{j:values[i%len(values)] for j,values in candidates.items()}
                         for i in range(len(train_rows))]
    pair.bridges = {}
    diagnostics["collection_estimate"] = sum(r["cost"] for r in train_rows+dev)
    diagnostics["warm_forward_estimate_per_variant"] = (
        sum(r["ctx"].plan["b"] for r in train_rows)+3*sum(r["ctx"].plan["b"] for r in dev))
    diagnostics["variants"] = {}
    for name in VARIANTS:
        torch.manual_seed(SEED)
        result = warm_start(pair,train_rows,dev,name,rank)
        result["gate"] = calibrate(pair,name)
        diagnostics["variants"][name] = result
        print(name,"heldout average",sum(result["heldout"])/len(dev),result["gate"]["counts"],flush=True)
    return diagnostics
