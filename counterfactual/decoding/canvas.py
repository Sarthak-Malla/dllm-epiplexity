"""Canvas operations. Run python -m counterfactual.tests.pilot from the worktree."""
import torch

MASK = 126336
STOP = {126081, 126348}
EOS = 126081

def put(state, action):
    new = state.copy()
    for i, v in action.items():
        assert new[i] == MASK and v != MASK
        new[i] = v
    return new


def order(p, slots, size):
    # Match full-canvas topk tie handling while retaining only active logits.
    conf, ids = p.max(-1)
    scores = conf.new_full((size,), -torch.inf)
    scores[slots] = conf
    top = scores.topk(4).indices.tolist()
    rest = [i for i in scores.argsort(descending=True).tolist() if i in slots and i not in top]
    return top + rest, dict(zip(slots, ids.tolist()))


def active(state):
    start = state.index(MASK) if MASK in state else len(state)
    if start == len(state) or EOS in state[:start]:
        return []
    return [k for k in range(start, (start // 16 + 1)*16) if state[k] == MASK]
