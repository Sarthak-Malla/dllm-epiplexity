"""One text intervention per branch. CPU fixtures via counterfactual.tests.transfer."""
import time
from .canvas import order

POINTS = (16,64,112)
MODELS = ("llada","dream")
SHARD = 16
STARTS = tuple(range(0,96,SHARD))


def generate(predict,state,mask,stops,end,k=4):
    calls = 0
    while mask in state:
        first = state.index(mask)
        if first >= end or stops.intersection(state[:first]):
            break
        slots = [i for i in range(first,min((first//16+1)*16,end)) if state[i]==mask]
        count = min(k,len(slots))
        ranked,tokens = order(predict(state,slots),slots,len(state),count)
        for i in ranked[:count]:
            state[i] = tokens[i]
        calls += 1
    return state,calls


def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)


def translate(source,target,ids):
    if set(source.all_special_ids).intersection(ids):
        return None
    text = decode(source,ids)
    if not text or "\ufffd" in text:
        return None
    encoded = target.encode(text,add_special_tokens=False)
    if set(target.all_special_ids).intersection(encoded) or decode(target,encoded)!=text:
        return None
    return encoded


def run(receiver,models,size):
    tok,ids,forward,mask,stops = models[receiver]
    def predict(state,slots):
        return forward(ids,state,slots)
    start = time.perf_counter()
    native,calls = generate(predict,[mask]*size,mask,stops,size)
    result = {"native":dict(output=native,calls=calls,seconds=time.perf_counter()-start)}
    for point in POINTS:
        prefix = native[:point]
        for donor in MODELS:
            start = time.perf_counter()
            key = ("self" if donor==receiver else "cross")+f"_{point}"
            other,question,propose,other_mask,other_stops = models[donor]
            entry = dict(output=native,calls=calls,proposal_calls=0,status="finished")
            if not stops.intersection(prefix) and mask not in prefix:
                context = translate(tok,other,prefix)
                entry["status"] = "prefix"
                if context is not None and len(context)+len(question)+size-point<=4096:
                    def draft(state,slots):
                        return propose(question+context,state,slots)
                    proposal,n = generate(draft,[other_mask]*(size-point),other_mask,other_stops,16,2)
                    chunk = proposal[:16]
                    entry.update(proposal_calls=n,proposal=chunk,calls=calls+n,status="terminal")
                    if not other_stops.intersection(chunk) and other_mask not in chunk:
                        tokens = translate(other,tok,chunk)
                        entry["status"] = "fragment"
                        if tokens and point+len(tokens)<size:
                            initial = prefix+tokens+[mask]*(size-point-len(tokens))
                            output,m = generate(predict,initial,mask,stops,size)
                            entry.update(output=output,calls=point//4+n+m,status="used",
                                         inserted=tokens,continuation_calls=m)
            entry["seconds"] = time.perf_counter()-start
            result[key] = entry
    return result
