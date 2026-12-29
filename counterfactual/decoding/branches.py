"""One independent intervention per sampled quarter. Run python -m counterfactual.tests.diagnostic."""
from collections import Counter
import random

from .canvas import MASK, active, order, put
from .disagreement import frame


def diagnose(predict, size, seed, policy=None):
    calls = Counter()

    def get(m, state, slots):
        calls[m] += 1
        return predict(m, state, slots)

    state = [MASK]*size
    frames, choices, previous = [], {}, {"a":{}, "b":{}}
    while slots := active(state):
        t = len(frames)
        a, b = (get(m, state, slots) for m in "AB")
        info, acts = frame(a, b, slots, size, previous, seed*1000+t)
        if policy is not None:
            acts = policy(info, b, slots, size, seed*1000+t)
        if acts:
            choices[t] = state, acts
        frames.append(info)
        state = put(state, info["B"])
    base = state
    for t, f in enumerate(frames):
        f["quarter"] = 4*t//len(frames)
        f["later_match"] = [int(base[k] == f["A"][k]) for k in f["A"] if k not in f["B"]]
    trials = []
    rng = random.Random(seed)
    for q in range(4):
        eligible = [t for t in choices if frames[t]["quarter"] == q]
        if not eligible:
            continue
        t = rng.choice(eligible)
        f = frames[t]
        state, actions = choices[t]
        completed, cache, odds = {}, {}, {}
        for name, action in actions.items():
            cache_key = tuple(sorted(action.items()))
            if cache_key not in cache:
                s = put(state, action)
                while slots := active(s):
                    p = get("B", s, slots)
                    if f["i"] in slots and "direct" in actions and sum(v!=MASK for v in s)==4*(t+1):
                        v = p[slots.index(f["i"])].clamp_min(1e-35).log()
                        odds[cache_key] = float(v[f["ai"]]-v[f["bi"]])
                    rank, tokens = order(p, slots, size)
                    n = 5 if len(slots)%4 == 1 else 4
                    s = put(s, {k:tokens[k] for k in rank[:n]})
                cache[cache_key] = s
            completed[name] = cache[cache_key]
        gamma = None
        if "context" in actions:
            lp, lc = (odds.get(tuple(sorted(actions[k].items()))) for k in ("position","context"))
            gamma = lc-lp if lc is not None and lp is not None else None
        trials.append(dict(step=t, quarter=q, eligible=len(eligible), actions=actions,
                           outputs=completed, gamma=gamma))
    return dict(frames=frames, trials=trials, base=base, calls=dict(calls))


def standalone(predict, size):
    state = [MASK]*size
    calls = 0
    while slots := active(state):
        rank, tokens = order(predict(state, slots), slots, size)
        state = put(state, {i:tokens[i] for i in rank[:4]})
        calls += 1
    return state, calls
