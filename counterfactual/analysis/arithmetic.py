"""Locate explicit calculations in saved E11 baselines via python -m counterfactual.analysis.arithmetic."""
from ..tasks.arithmetic import locate
from statistics import median
from .runs import RESULTS, rows, save, now
from .exposure import report

if __name__=="__main__":
    from ..experiments.models import tokenizer
    source = report("full",None)
    tok = tokenizer()
    records = {r["doc"]:locate(r["arms"]["base"],tok) for name in source["inputs"]
               for r in rows(RESULTS/"E11"/name/"gsm8k.jsonl")}
    steps = sorted(v["step"] for v in records.values() if v)
    summary = dict(total=len(records),detected=len(steps),median_step=median(steps),
                   through={n:sum(x<=n for x in steps) for n in (4,8,12,16,20,24,32)})
    path = RESULTS/"reports"/"E11"/("arithmetic-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,dict(inputs=source["inputs"],records=records,summary=summary))
    print(path,summary)
