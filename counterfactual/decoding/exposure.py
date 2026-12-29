"""Temporary prompt exposure. CPU fixtures: python -m counterfactual.tests.exposure."""
from .canvas import MASK, active, order, put
from ..tasks.exposure import KINDS

DURATIONS = (1,2,4,8)
ARMS = {"base":("base",0), **{f"{kind}_{n}":(kind,n) for kind in KINDS for n in (*DURATIONS,"always")}}


def decode(predict,size,plans=ARMS,offsets=None):
    """Memoize greedy actions only for identical prompt variant and identical B canvas."""
    cache, arms = {}, {}
    for name,(kind,limit) in plans.items():
        start = offsets(name,arms) if offsets else 0
        state = [MASK]*size
        trace = []
        while slots := active(state):
            context = kind if limit=="always" or start<=len(trace)<start+limit else "base"
            key = context,tuple(state)
            if key not in cache:
                rank,tokens = order(predict(context,state,slots),slots,size)
                cache[key] = {i:tokens[i] for i in rank[:4]}
            move = cache[key]
            trace.append([context,move])
            state = put(state,move)
        arms[name] = dict(trace=trace,output=state)
    return dict(arms=arms,forwards=len(cache))
