"""Run python -m counterfactual.analysis.structure first|full [--jobs job-ID-r0 ...]."""
import argparse
import json
from scipy.stats import binomtest
from .runs import RESULTS, digest, rows, now, save
from .landscape import effects
from .exposure import check_row
from ..tasks.structure import COHORT, OLD, OPENINGS, SHARDS, SIZE, fingerprint
from ..decoding.structure import PLANS
from ..decoding.exposure import ARMS

MATCH = ("correct","incorrect")
MATH = {k:ARMS[k] for k in ("base","correct_4","incorrect_4")}
MATH.update(late_correct=("correct",4),late_incorrect=("incorrect",4))
PRIMARY = (("fixed_base","free_base","syntax"),("fixed_base","free_base","grade"),
           ("fixed_call","fixed_base","grade"),("fixed_correct","fixed_call","grade"),
           ("fixed_correct","fixed_incorrect","grade"))


def validate(folder,m):
    first = m["first"]
    sha = fingerprint()
    data = {"gsm8k":json.loads(OLD.read_text())["gsm8k"],"mbpp":json.loads(COHORT.read_text())}
    if (m["count"]!=SHARDS[first] or m["cohort_sha256"]!=sha or
            set(folder.glob("*.jsonl"))!={folder/f"{t}.jsonl" for t in data}):
        raise ValueError("Unexpected cohort or shard")
    result = {}
    for t,batch in data.items():
        path = folder/f"{t}.jsonl"
        if digest(path)!=m["outputs"][path.name]:
            raise ValueError("Changed output")
        result[t] = rows(path)
        for i,r in zip(range(first,first+m["count"]),result[t],strict=True):
            if (r["index"],r["doc"],r["source"])!=(i,batch[i]["doc"],sha):
                raise ValueError("Invalid row")
            if t=="gsm8k":
                loc = r["location"]
                if loc is not None:
                    step,slot = loc["step"],loc["slot"]
                    trace = r["arms"]["base"]["trace"]
                    if (not 1<=step<=len(trace) or str(slot) not in trace[step-1][1]
                            or loc["block"]!=slot//16+1):
                        raise ValueError("Invalid operator location")
                start = 4*(loc["block"]-1) if loc else 256
                check_row(r,256,MATH,MATCH,dict(late_correct=start,late_incorrect=start))
            else:
                for opening in OPENINGS:
                    check_row(r[opening],SIZE,PLANS,MATCH)
                    seen = {}
                    for a in r[opening]["arms"].values():
                        if (a["syntax"] not in (0,1) or a["grade"]>a["syntax"] or
                                seen.setdefault(tuple(a["output"]),a["syntax"])!=a["syntax"]):
                            raise ValueError("Invalid Python grade")
    return result


def contrast(batch,x,y,metric):
    pairs = [(i,a[x][metric]-a[y][metric]) for i,a in enumerate(batch)]
    result = effects(pairs)
    n = result["fixes"]+result["breaks"]
    result["p"] = binomtest(result["fixes"],n).pvalue if n else 1.
    return result


def summarize(data,full):
    code = [{o+"_"+k:a for o in OPENINGS for k,a in r[o]["arms"].items()} for r in data["mbpp"]]
    math = [r["arms"] for r in data["gsm8k"] if r["location"]]
    paired = {}
    primary = []
    for x,y,metric in PRIMARY:
        s = contrast(code,x,y,metric)
        paired[f"{x}_vs_{y}_{metric}"] = s
        primary.append(s)
    if full:
        last = 0.
        for i,s in enumerate(sorted(primary,key=lambda a:a["p"])):
            last = min(1.,max(last,(len(primary)-i)*s["p"]))
            s["holm_p"] = last
    for o in OPENINGS:
        for x,y in (("call","base"),("correct","base"),("incorrect","base"),
                    ("correct","call"),("correct","incorrect")):
            for metric in ("syntax","grade"):
                key = f"{o}_{x}_vs_{o}_{y}_{metric}"
                if key not in paired:
                    paired[key] = contrast(code,o+"_"+x,o+"_"+y,metric)
    timing = {}
    if math:
        for x,y in (("late_correct","base"),("late_correct","correct_4"),
                    ("late_correct","late_incorrect"),("late_incorrect","base"),("correct_4","base")):
            timing[x+"_vs_"+y] = contrast(math,x,y,"grade")
    def counts(group,metrics):
        return {k:{metric:sum(a[k][metric] for a in group) for metric in metrics}
                for k in group[0]} if group else {}
    costs = {}
    for task,batch in data.items():
        records = batch if task=="gsm8k" else [r[o] for r in batch for o in OPENINGS]
        costs[task] = {k:sum(a[k] for a in records) for k in ("seconds","forwards")}
    return dict(prompts_per_task=len(code),costs=costs,
                mbpp=dict(arms=counts(code,("syntax","grade")),paired=paired),
                gsm8k=dict(eligible=len(math),arms=counts(math,("grade",)),paired=timing,
                           post_removal={k:sum(len(r["arms"][k]["trace"])>4*r["location"]["block"]
                                              for r in data["gsm8k"] if r["location"])
                                         for k in ("late_correct","late_incorrect")}))


def report(scope,jobs):
    wanted = {0} if scope=="first" else set(SHARDS)
    shards,sources,versions = {},{},set()
    for path in sorted((RESULTS/"E12").glob("*/manifest.json")):
        m = json.loads(path.read_text())
        i = m["first"]
        if i not in wanted or (jobs and path.parent.name not in jobs):
            continue
        if i in shards or m["state"]!="complete" or m["mode"]!="structure":
            raise ValueError("Select unique complete attempts via --jobs")
        shards[i] = validate(path.parent,m)
        sources[path.parent.name] = m["outputs"]
        versions.add(m["fingerprint"])
    if set(shards)!=wanted or len(versions)!=1 or (jobs and set(jobs)!=set(sources)):
        raise ValueError("Incomplete or incompatible attempts")
    data = {t:[r for i in sorted(shards) for r in shards[i][t]] for t in ("gsm8k","mbpp")}
    return dict(scope=scope,inputs=sources,fingerprint=versions.pop(),cohort=fingerprint(),
                **summarize(data,scope=="full"))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scope",choices=("first","full"))
    parser.add_argument("--jobs",nargs="+")
    args = parser.parse_args()
    result = report(args.scope,args.jobs)
    path = RESULTS/"reports"/"E12"/(args.scope+"-"+now().replace(":","-")+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    save(path,result)
    print(path,result["prompts_per_task"],result["mbpp"]["arms"],result["gsm8k"]["eligible"])
