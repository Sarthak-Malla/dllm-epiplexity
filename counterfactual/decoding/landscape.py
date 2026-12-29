"""B-only sampling for E09. Check with python -m counterfactual.tests.landscape."""
import random
from .canvas import STOP, order


def alternatives(info, b, slots, size, seed):
    # The shared frame also contains E02-specific disagreement targets. Never use them.
    for key in ("i","j","ai","bi","aj","bj"):
        info.pop(key, None)
    rank, tokens = order(b, slots, size)
    outside = [k for k in rank[4:] if tokens[k] not in STOP]
    if not outside or any(v in STOP for v in info["B"].values()):
        return None
    rng = random.Random(seed)
    target = rng.choice(rank[:4])
    common = {k:v for k,v in info["B"].items() if k != target}
    other = rng.choice(outside)
    info.update(i=target, j=outside[0], random_j=other)
    return dict(delay=common, swap={**common, outside[0]:tokens[outside[0]]},
                random={**common, other:tokens[other]})
