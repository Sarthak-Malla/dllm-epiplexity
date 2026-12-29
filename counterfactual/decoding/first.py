"""Original first eligible fork. Run python -m counterfactual.tests.pilot."""
from collections import Counter
import random

import torch

from .canvas import MASK, STOP, put

ARMS = ("base", "delay", "random", "b_self", "position", "context", "direct", "pool")


def rank(probs, state, end):
    conf, token = probs.max(-1)
    allowed = torch.tensor([v == MASK and i < end for i, v in enumerate(state)], device=conf.device)
    scores = conf.masked_fill(~allowed, -torch.inf)
    order = scores.topk(4).indices.tolist()
    rest = [i for i in scores.argsort(descending=True).tolist() if i not in order and state[i] == MASK and i < end]
    return order + rest, token.tolist()


def experiment(predict, seed, size=256):
    calls = Counter()

    def get(model, state):
        calls[model] += 1
        return predict(model, state)

    def finish(state):
        while MASK in state:
            end = (state.index(MASK) // 16 + 1) * 16
            order, tokens = rank(get("B", state), state, end)
            count = 5 if len(order) % 4 == 1 else 4
            state = put(state, {i: tokens[i] for i in order[:count]})
        return state

    state = [MASK] * size
    for step in range(size // 4):
        end = (step // 4 + 1) * 16
        b = get("B", state)
        order, bt = rank(b, state, end)
        base = {i: bt[i] for i in order[:4]}
        if step % 4 == 3 or 126081 in state[:state.index(MASK)]:
            state = put(state, base)
            continue
        a = get("A", state)
        ao, at = rank(a, state, end)
        disputed = [i for i in base if bt[i] != at[i] and not STOP.intersection((bt[i], at[i]))]
        eligible = [i for i in order[4:] if not STOP.intersection((bt[i], at[i]))]
        if not disputed or not eligible:
            state = put(state, base)
            continue
        i = disputed[-1]
        j = next(k for k in ao if k in eligible)
        r = random.Random(seed).choice(eligible)
        other = {k: v for k, v in base.items() if k != i}
        fo, ft = rank((a+b)/2, state, end)
        actions = dict(base=base, delay=other, random={**other, r: bt[r]},
                       b_self={**other, eligible[0]: bt[eligible[0]]},
                       position={**other, j: bt[j]}, context={**other, j: at[j]},
                       direct={**other, i: at[i]}, pool={k: ft[k] for k in fo[:4]})
        # Paired probes have identical three common commits. Compare logits via log probabilities.
        def odds(s):
            p = get("B", s)[i].clamp_min(1e-35).log()
            return (p[at[i]] - p[bt[i]]).item()

        lp = odds(put(state, actions["position"]))
        lc = lp if at[j] == bt[j] else odds(put(state, actions["context"]))
        prefix = dict(calls)
        outputs, cache, costs = {}, {}, {}
        for arm, action in actions.items():
            key = tuple(sorted(action.items()))
            if key not in cache:
                start = calls["B"]
                cache[key] = finish(put(state, action))
                costs[arm] = calls["B"] - start
            else:
                costs[arm] = 0
            outputs[arm] = cache[key]
        return dict(step=step, i=i, j=j, a_i=at[i], b_i=bt[i], a_j=at[j], b_j=bt[j],
                    log_odds_position=lp, log_odds_context=lc, gamma=lc-lp,
                    actions=actions, prefix_calls=prefix, suffix_calls=costs,
                    calls=dict(calls), outputs=outputs)
    return dict(step=None, calls=dict(calls), outputs=dict.fromkeys(ARMS, state))
