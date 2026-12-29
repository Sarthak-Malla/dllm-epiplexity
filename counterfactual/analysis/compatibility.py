"""CPU opportunity audit via python -m counterfactual.analysis.compatibility."""
from collections import Counter
from .runs import RESULTS, rows, save, now
from .sensitivity import report
from ..decoding.compatibility import candidates,eligible


def audit():
    source = report("full",None)
    tables = {}
    for task in source["tasks"]:
        counts = Counter()
        for job in source["inputs"]:
            for r in rows(RESULTS/"E09i"/job/f"{task}.jsonl"):
                outputs = {c["commits"]:c["arms"]["baseline"]["output"]
                           for c in r["configs"] if c["block"]==16}
                counts["total"] += 1
                fork = candidates(outputs)
                if fork is None:
                    counts["no_fork"] += 1
                    continue
                start,blocks = fork
                counts[f"distinct_{len(blocks)}"] += 1
                if eligible(blocks):
                    counts["eligible"] += 1
                    counts["eligible_first_block"] += int(start==0)
        tables[task] = dict(counts)
    return dict(inputs=source["inputs"],fingerprint=source["fingerprint"],tasks=tables)


if __name__=="__main__":
    result = audit()
    path = RESULTS/"reports"/"E13"/("coverage-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path,result["tasks"])
