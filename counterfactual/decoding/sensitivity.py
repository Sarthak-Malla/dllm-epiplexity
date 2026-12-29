"""Block and commitment sweep. CPU checks via python -m counterfactual.tests.sensitivity."""
import random
import torch

from .canvas import MASK, STOP, active, order, put
from .validation import ARMS

GRID = ((16,1),(16,2),(16,4),(16,8),(32,4),(32,8))


def schedule(index, arm, k):
    rng = random.Random(911000+index)
    rank = int(rng.random()*k)
    at = rng.choice((0,32,64,96))
    return (None if arm=="baseline" else at if arm=="random" else 32),rank


def sweep(predict, size, index, block, k):
    if (block,k) not in GRID or size%block:
        raise ValueError("Unsupported configuration")
    cache = {}

    def observe(state, slots):
        key = tuple(state)
        if key not in cache:
            p = predict(state,slots)
            ranked,tokens = order(p,slots,size,k)
            entropy = torch.special.entr(p).sum(-1).tolist()
            cache[key] = ranked,tokens,dict(zip(slots,entropy))
        return cache[key]

    arms = {}
    for arm in ARMS:
        at, rank = schedule(index,arm,k)
        state = [MASK]*size
        calls = 0
        edit = pending = None
        while slots := active(state,block):
            ranked,tokens,entropy = observe(state,slots)
            action = {i:tokens[i] for i in ranked[:k]}
            if pending is not None:
                i,token = pending
                action = {i:token,**{j:tokens[j] for j in [j for j in ranked if j!=i][:k]}}
                pending = None
            elif calls*k==at and not STOP.intersection(action.values()):
                i = max(action,key=entropy.get) if arm=="entropy" else ranked[rank]
                pending = i,action.pop(i)
                edit = dict(step=calls,position=i,rank=ranked.index(i),token=pending[1])
            state = put(state,action)
            calls += 1
        if pending is not None:
            raise RuntimeError("Unrestored token")
        arms[arm] = dict(output=state,calls=calls,edit=edit)
    return dict(block=block,commits=k,arms=arms,forwards=len(cache))
