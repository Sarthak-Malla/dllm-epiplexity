"""Budgeted recurrent feedback. CPU checks via python -m counterfactual.tests.response."""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .feedback import Prefix, prompt_weights
from .canvas import order

ARMS = ("llada", "dream", "live", "null", "wrong", "shuffled", "early", "late", "held",
        "raw", "static", "placebo")
VARIANTS = ("live", "raw", "static", "placebo")
RANK = 64


def cost(model, length, head=16):
    """Dense matrix FLOP estimate including attention and projected positions."""
    depth,d,kv,ff,vocab = (32,4096,4096,12288,126464) if model=="b" else (28,3584,512,18944,152064)
    return depth*(2*length*(2*d*d+2*d*kv+3*d*ff)+4*length**2*d)+2*head*d*vocab


def budget(size, nb, nd):
    if size%16 or size<32:
        raise ValueError("Use full blocks")
    b = cost("b",nb+size)
    d = cost("d",nd+size)
    read = cost("d",nd+5*size//4,0)
    reads = 1+len(range(16,size,32))
    cap = size//2*b
    steps = dict(llada=size//2, dream=cap//d, live=(99*cap//100-reads*read)//b)
    if not all(size//16<=v<=size for v in steps.values()):
        raise ValueError("Infeasible step allocation")
    return dict(b=b,d=d,read=read,cap=cap,steps=steps,reads=reads)


def charge(plan,arm,calls,reads):
    # Reserve the entire 1% even under early termination. Report core operations separately.
    core = calls*plan["d" if arm=="dream" else "b"]+reads*plan["read"]
    return core+(0 if arm in ("llada","dream") else math.ceil(plan["cap"]/100))


def schedule(size,steps):
    blocks = size//16
    for j in range(blocks):
        count = (j+1)*steps//blocks-j*steps//blocks
        if not 1<=count<=16:
            raise ValueError("Infeasible schedule")
        yield 16*j, [(i+1)*16//count-i*16//count for i in range(count)]


def run_head(model, x, start, edit=None, width=16):
    """Limit projection to the active block. LLaDA block 24 returns (states, cache)."""
    head = model.get_output_embeddings()
    def limit(module,args):
        return (args[0][:,start:start+width],)
    def modify(module,args,output):
        return (edit(output[0]),*output[1:])
    hooks = [head.register_forward_pre_hook(limit)]
    try:
        if edit is not None:
            hooks.append(model.model.transformer.blocks[23].register_forward_hook(modify))
        result = model(x,use_cache=False).logits[0].float()
        if result.shape[0]!=width:
            raise RuntimeError("Unexpected vocabulary head")
        return result
    finally:
        for hook in hooks:
            hook.remove()


def pooled(read,h):
    return F.normalize(read @ h[0,:read.shape[1]].float(),dim=-1)


def resize(t,n):
    return F.interpolate(t.T.unsqueeze(0),size=n,mode="linear",align_corners=False)[0].T


def matched(other,truth):
    return F.normalize(resize(other,len(truth)),dim=1)*truth.norm(dim=1,keepdim=True)


def features(db,prev,progress):
    n = len(db)
    loc = torch.linspace(0,1,n,device=db.device)[:,None]
    extra = db.new_tensor([*progress,float(prev is None),1.]).expand(n,-1)
    return torch.cat([db,torch.zeros_like(db) if prev is None else prev,loc,extra],1)


def apply_write(h,write,change):
    """Bound each receiver token update by 2% of its pre-write norm."""
    if change is None:
        return h
    q = h[:,:len(write)]
    delta = write @ change
    limit = .02*q.float().norm(dim=-1,keepdim=True)
    delta = delta / delta.norm(dim=-1,keepdim=True).clamp_min(1.) * limit
    return torch.cat([(q.float()+delta).to(h.dtype),h[:,len(write):]],1)


class Bridge(nn.Module):
    def __init__(self,width,rank=RANK):
        super().__init__()
        self.down = nn.Linear(rank,rank,bias=False)
        self.up = nn.Linear(rank,width,bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Linear(rank,1)
        self.register_buffer("calibration",torch.zeros(rank+1))

    def forward(self,message):
        z = torch.tanh(self.down(message))
        response = self.up(z)*torch.sigmoid(self.gate(z))
        # Bounded signed adjustment. With no informative flips, keep the warm-start gate.
        scale = 1+torch.tanh((message.mean(0)*self.calibration[:-1]).sum()+self.calibration[-1])
        return response/response.norm(dim=1,keepdim=True).clamp_min(1.)*(scale/2)


def project(delta,basis):
    center, directions, scale = basis
    return ((delta-center) @ directions)/scale


@dataclass
class Pair:
    b: object
    d: object
    bt: object
    dt: object
    maps: object = None
    bridges: object = None


class Context:
    def __init__(self,pair,question,ids,size):
        self.pair,self.size = pair,size
        self.bids,self.dids = ids
        self.plan = budget(size,len(self.bids),len(self.dids))
        self.capacity = size*5//4
        self.bread,self.write = [t.to(pair.b.device) for t in
            prompt_weights(pair.bt,self.bids,question,pair.dt.byte_decoder)]
        self.dread = prompt_weights(pair.dt,self.dids,question,pair.dt.byte_decoder)[0].to(pair.d.device)

    def tensor(self,state,dream=False):
        p = self.pair
        model,ids = (p.d,self.dids) if dream else (p.b,self.bids)
        return torch.tensor([ids+list(state)],device=model.device)

    def bforward(self,state,start,edit=None):
        return run_head(self.pair.b,self.tensor(state),len(self.bids)+start,edit)

    def dforward(self,state,start):
        return run_head(self.pair.d,self.tensor(state,True),len(self.dids)+start-1)

    @torch.no_grad()
    def read(self,prefix):
        state = list(prefix.donor)+[self.pair.dt.mask_token_id]*(self.capacity-len(prefix.donor))
        hidden = self.pair.d.model(input_ids=self.tensor(state,True),use_cache=False,return_dict=True)[0]
        return pooled(self.dread,hidden).to(self.pair.b.device)


@torch.no_grad()
def alternative_reads(ctx,output):
    """A separate diagnostic replay of the full-budget receiver for wrong-history controls."""
    p = ctx.pair
    prefix = Prefix()
    last = ctx.read(prefix)
    result = {}
    for j in range(16,ctx.size,32):
        if p.bt.eos_token_id in output[:j] or p.bt.mask_token_id in output[:j]:
            break
        prefix,status = prefix.advance(p.bt,p.dt,output[:j],ctx.capacity)
        if status=="accepted":
            now = ctx.read(prefix)
            result[j] = (project(now-last,p.maps["d"]),len(prefix.donor))
            last = now
    return result


class Channel:
    """One channel per trajectory. Refreshes see only the already committed prefix."""
    def __init__(self,ctx,arm,alternative=None,bank=None,suppress=None):
        self.ctx,self.arm,self.alternative,self.bank = ctx,arm,alternative,bank
        self.suppress = suppress
        self.prefix = Prefix()
        self.initial = self.d = ctx.read(self.prefix)
        self.b = self.prev = self.change = self.held = None
        self.messages,self.events,self.inputs = {},[],{}
        self.reads = 1

    def refresh(self,state,start):
        ctx,p = self.ctx,self.ctx.pair
        prefix,status = self.prefix.advance(p.bt,p.dt,state[:start],ctx.capacity)
        self.change = None
        event = dict(start=start,status=status,write=False)
        self.events.append(event)
        if status!="accepted":
            return None
        current = ctx.read(prefix)
        self.reads += 1
        old = self.prefix
        progress = (start/ctx.size,len(prefix.donor)/ctx.capacity,
                    (start-len(old.source))/ctx.size,(len(prefix.donor)-len(old.donor))/ctx.capacity)
        event.update(length=len(prefix.donor),bytes=current.numel()*current.element_size())
        dd = current-self.d
        self.prefix,self.d = prefix,current

        def first(h):
            hb = pooled(ctx.bread,h)
            maps = p.maps
            db = project(hb-self.b,maps["b"])
            x = features(db,self.prev,progress)
            self.b,self.prev = hb,db
            raw = project(dd,maps["d"])
            msg = raw-x@maps["ridge"]
            self.messages[start] = (raw, msg)
            mode = self.arm
            if mode=="wrong":
                # Read an independently generated same-prompt history at the same offset.
                other = self.alternative.get(start)
                if other is None or torch.equal(other[0],raw):
                    event["control"] = "unmatched"
                else:
                    event["control"] = "substituted"
                    event["alternative_length"] = other[1]
                    msg = other[0]-x@maps["ridge"]
            if mode in ("shuffled","placebo"):
                donor = self.bank
                if isinstance(donor,dict):
                    donor = donor[min(donor,key=lambda k:abs(k-start/ctx.size))]
                msg = matched(donor,msg)
            if mode=="raw":
                msg = raw
            if mode=="static":
                msg = project(self.initial,maps["static"])
            enabled = (mode!="null" and (mode!="early" or start==16)
                       and (mode!="late" or start==16+32*math.ceil((ctx.size/2-16)/32))
                       and start!=self.suppress)
            if mode=="held":
                if start==16:
                    self.held = msg
                msg = self.held
            if msg is not None and enabled:
                variant = mode if mode in VARIANTS else "live"
                self.inputs[start] = msg
                self.change = p.bridges[variant](msg)
                event.update(write=True,norm=float(self.change.norm()))
            event["residual"] = float(self.messages[start][1].norm())
            return apply_write(h,ctx.write,self.change)
        return first

    def edit(self,state,start):
        if start==0:
            def baseline(h):
                self.b = pooled(self.ctx.bread,h)
                return h
            return baseline
        if start%32==16:
            return self.refresh(state,start)
        return None


@torch.no_grad()
def generate(ctx,arm,alternative=None,bank=None,suppress=None):
    if arm not in ARMS:
        raise ValueError("Unknown feedback policy")
    d = arm=="dream"
    p = ctx.pair
    tok = p.dt if d else p.bt
    stops = {tok.eos_token_id}
    if d:
        stops.add(tok.convert_tokens_to_ids("<|im_end|>"))
    mask = tok.mask_token_id
    state = [mask]*ctx.size
    plan = ctx.plan
    channel = None if arm in ("llada","dream") else Channel(ctx,arm,alternative,bank,suppress)
    steps = plan["steps"][arm if channel is None else "live"]
    trace = []
    for start,counts in schedule(ctx.size,steps):
        for i,k in enumerate(counts):
            if d:
                logits = ctx.dforward(state,start)
            else:
                edit = None
                if channel:
                    edit = channel.edit(state,start) if i==0 else None
                    if edit is None and channel.change is not None:
                        edit = lambda h: apply_write(h,ctx.write,channel.change)
                logits = ctx.bforward(state,start,edit)
            slots = [j for j in range(start,start+16) if state[j]==mask]
            logits[:,mask] = -torch.inf
            probs = logits[[j-start for j in slots]].softmax(-1)
            ranked,tokens = order(probs,slots,ctx.size,k)
            trace.append(ranked[:k])
            for j in ranked[:k]:
                state[j] = tokens[j]
            first = state.index(mask) if mask in state else ctx.size
            if stops.intersection(state[:first]):
                break
        if stops.intersection(state[:first]):
            break
    end = next((i for i,t in enumerate(state) if t in stops),ctx.size)
    reads = channel.reads if channel else 0
    total = charge(plan,arm,len(trace),reads)
    if total>plan["cap"] or mask in state[:end]:
        raise ValueError("Incomplete answer or budget overrun")
    record = dict(answer=tok.decode(state[:end],skip_special_tokens=True),output=state,
                  calls=len(trace),commits=trace,reads=reads,estimated=total,
                  events=channel.events if channel else [])
    return record, channel
