"""Inspect operator locations via python -m counterfactual.analysis.arithmetic."""
import re
from ..decoding.canvas import EOS

# Strict surface proxy. Locate the first explicit operator between two numbers.
EXPR = re.compile(r"\d\s*(?P<op>[+*/−÷×-]|\\(?:times|div|cdot))\s*[$]?\d")


def locate(arm,tok):
    ids = arm["output"]
    ids = ids[:ids.index(EOS)] if EOS in ids else ids
    text = tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    match = EXPR.search(text)
    if not match:
        return None
    for i in range(len(ids)):
        prefix = tok.decode(ids[:i+1],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if len(prefix)>match.start("op") and text.startswith(prefix):
            step = next(n for n,(_,move) in enumerate(arm["trace"],1) if str(i) in move or i in move)
            return dict(slot=i,block=i//16+1,step=step,snippet=text[max(0,match.start()-14):match.end()+14])
    raise ValueError("Unmapped operator")


