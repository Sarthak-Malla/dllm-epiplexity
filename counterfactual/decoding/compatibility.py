"""Score intact B blocks. Run python -m counterfactual.tests.compatibility on CPU."""
import torch
from .canvas import MASK, STOP

SCHEDULES = (4,2,1,8)


def candidates(outputs):
    """Find the first shared-prefix fork. Index zero is native B."""
    if set(outputs)!=set(SCHEDULES) or len({len(x) for x in outputs.values()})!=1 or len(outputs[4])%16:
        raise ValueError("Expected aligned 16-token schedules")
    for start in range(0,len(outputs[4]),16):
        blocks = list(dict.fromkeys(tuple(outputs[k][start:start+16]) for k in SCHEDULES))
        if any((STOP|{MASK}).intersection(b) for b in blocks):
            return None
        if len(blocks)>1:
            return start,blocks
    return None


def eligible(blocks):
    return all(len({tuple(b[i:i+8]) for b in blocks})>=3 for i in (0,8))


def center(matrix):
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not torch.isfinite(matrix).all():
        raise ValueError("Expected finite square scores")
    return matrix-matrix.mean(0,keepdim=True)-matrix.mean(1,keepdim=True)+matrix.mean()


def select(matrix):
    """Use native B on a numerical tie at the top."""
    scores = center(matrix.double()).diag()
    winners = (scores.max()-scores<=1e-6).nonzero().flatten()
    return int(winners.item()) if len(winners)==1 else 0


def score(predict,state,blocks):
    """predict(canvas, slots) returns a probability tensor as in experiments.models."""
    if not eligible(blocks) or any(len(b)!=16 or (STOP|{MASK}).intersection(b) for b in blocks):
        raise ValueError("Need diverse completed nonterminal blocks")
    start = state.index(MASK)
    if start%16 or len(state)-start<16 or any(v!=MASK for v in state[start:]):
        raise ValueError("Expected a fresh block and masked suffix")
    directions = []
    for offset in (0,8):
        shown = start+offset
        hidden = start+8-offset
        targets = [b[8-offset:16-offset] for b in blocks]
        rows = []
        for b in blocks:
            canvas = state.copy()
            canvas[shown:shown+8] = b[offset:offset+8]
            p = predict(canvas,list(range(hidden,hidden+8)))
            ids = torch.tensor(targets,device=p.device)
            values = p.gather(1,ids.T).T.double().clamp_min(1e-30).log().mean(1)
            rows.append(values)
        directions.append(torch.stack(rows))
    return (directions[0]+directions[1].T)/2


def trial(size,block,generate,evaluate):
    """Run live or replay recorded actions. No task labels enter this function."""
    from .canvas import active
    start = (block-1)*16
    end = start+16
    if start<0 or end>size or size%16:
        raise ValueError("Invalid block")
    initial = [MASK]*size
    prefix = generate("prefix","B",initial,start,4)
    mapping,blocks,matrices = {},[],{}
    choices = {key:0 for key in ("A","B","raw_A","raw_B")}
    if not active(prefix):
        reason = "finished"
        mapping = {str(k):0 for k in SCHEDULES}
        branches = [prefix]
        budget = prefix
    else:
        for k in SCHEDULES:
            proposal = generate(f"proposal_{k}","B",prefix,end,k)
            chunk = proposal[start:end]
            if chunk not in blocks:
                blocks.append(chunk)
            mapping[str(k)] = blocks.index(chunk)
        if any(STOP.intersection(b) for b in blocks):
            reason = "stop"
        elif not eligible(blocks):
            reason = "diversity"
        else:
            reason = "eligible"
            for model in ("A","B"):
                matrix = evaluate(model,prefix,blocks)
                if matrix.shape!=(len(blocks),len(blocks)) or (matrix>1e-6).any():
                    raise ValueError("Invalid reconstruction scores")
                matrices[model] = matrix.tolist()
                choices[model] = select(matrix)
                raw = matrix.diag()
                top = (raw.max()-raw<=1e-6).nonzero().flatten()
                choices["raw_"+model] = int(top.item()) if len(top)==1 else 0
        branches = []
        for j,chunk in enumerate(blocks):
            state = prefix.copy()
            state[start:end] = chunk
            branches.append(generate(f"suffix_{j}","B",state,size,4))
        budget = generate("slow","B",prefix,min(start+128,size),2)
        budget = generate("tail","B",budget,size,4)
    # Independent native rerun catches any drift from sharing a prefix.
    native = generate("native","B",initial,size,4)
    if branches[0]!=native:
        raise ValueError("Native B replay mismatch")
    standalone = generate("standalone","A",initial,size,4)
    return dict(reason=reason,blocks=blocks,mapping=mapping,choices=choices,matrices=matrices,
                outputs=dict(native=native,standalone=standalone,budget=budget,
                             **{str(j):x for j,x in enumerate(branches)}))


def run(predict,size,block):
    """Record every generation action and per-stage model calls for a CPU replay."""
    import time
    from .canvas import active, order, put
    traces,costs = {},{}

    def generate(name,model,state,until,k):
        trace = traces[name] = []
        start = time.perf_counter()
        while (slots:=active(state)) and slots[0]<until:
            rank,tokens = order(predict(model,state,slots),slots,size,k)
            move = {i:tokens[i] for i in rank[:k]}
            trace.append([[i,t] for i,t in move.items()])
            state = put(state,move)
        costs[name] = dict(model=model,calls=len(trace),seconds=time.perf_counter()-start)
        return state

    def evaluate(model,state,blocks):
        start = time.perf_counter()
        matrix = score(lambda x,s:predict(model,x,s),state,blocks).cpu()
        costs["score_"+model] = dict(model=model,calls=2*len(blocks),seconds=time.perf_counter()-start)
        return matrix

    result = trial(size,block,generate,evaluate)
    result.update(traces=traces,costs=costs)
    return result
