"""Matched continuations for E09e/f. CPU fixtures: python -m counterfactual.tests.timing."""
import random

import torch

from .canvas import MASK, active, order, put

ARMS = ("reference", "forced", "refresh", "free", "swap", "other")


def integer_keys(action):
    return {int(k):v for k,v in action.items()}


def initial(frame, trial, seed):
    original = integer_keys(frame["B"])
    i = frame["i"]
    common = {k:v for k,v in original.items() if k != i}
    if len(common)!=3 or common != integer_keys(trial["actions"]["delay"]):
        raise ValueError("Wrong source target")
    other = random.Random(seed).choice(sorted(common))
    return dict(reference=original, forced=common, refresh=common, free=common,
                swap=integer_keys(trial["actions"]["swap"]),
                other={k:v for k,v in original.items() if k != other}), other


def commit(node, target, original, mode):
    rank = node["rank"]
    tokens = dict(zip(node["slots"], node["ids"]))
    if mode in ("forced","refresh","other"):
        rest = [k for k in rank if k != target][:4]
        return {target:tokens[target] if mode=="refresh" else original[target],
                **{k:tokens[k] for k in rest}}
    return {k:tokens[k] for k in rank[:5 if mode=="free" else 4]}


def replay(row, predict, grade):
    size = len(row["base"])
    nodes, cache, grades = [], {}, {}

    def observe(state, slots):
        key = tuple(state)
        if key not in cache:
            p = predict(state, slots)
            rank, tokens = order(p, slots, size)
            cache[key] = len(nodes)
            nodes.append(dict(slots=slots, rank=rank, ids=[tokens[k] for k in slots],
                              confidence=p.amax(-1).tolist(),
                              entropy=torch.special.entr(p).sum(-1).tolist()))
        return cache[key]

    def branch(prefix, action, original, target, arm):
        state = put(prefix,action)
        trace = []
        while slots := active(state):
            idx = observe(state,slots)
            move = commit(nodes[idx],target,original,arm if not trace else None)
            trace.append(dict(node=idx,action=move))
            state = put(state,move)
        key = tuple(state)
        if key not in grades:
            grades[key] = int(grade(state))
        return dict(initial=action,target=target,trace=trace,output=state,grade=grades[key])

    state = [MASK]*size
    trials = {t["step"]:t for t in row["trials"]}
    results = []
    for step,frame in enumerate(row["frames"]):
        original = integer_keys(frame["B"])
        if step in trials:
            t = trials[step]
            actions, other = initial(frame,t,910000+row["index"]*1000+step)
            arms = {arm:branch(state,actions[arm],original,
                               other if arm=="other" else frame["i"],arm) for arm in ARMS}
            results.append(dict(step=step,quarter=t["quarter"],arms=arms))
        state = put(state,original)
    if state != row["base"] or len(results)!=len(trials):
        raise ValueError("Failed to reconstruct E09 trajectory")
    return dict(nodes=nodes,calls=len(nodes),trials=results)
