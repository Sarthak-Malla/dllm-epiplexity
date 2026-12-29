"""Run python -m counterfactual.analysis.runs for local status. Use --paired first or full to summarize."""
import argparse

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .compare import compare

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TASKS = ("gsm8k", "humaneval")
PAIR = re.compile(r"pair-([0-5])-(gsm8k|humaneval)-(\d+)\.jsonl")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, record):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def cohort(index):
    return range(4) if index == 0 else range(4+12*(index-1), 4+12*index)


def start(folder, mode, first, count):
    folder.mkdir(parents=True, exist_ok=False)
    files = [p for package in ("decoding","tasks","experiments","slurm","analysis")
             for p in (ROOT/package).iterdir() if p.suffix in (".py",".txt",".sbatch",".sh")]
    hashes = {str(p.relative_to(ROOT)):digest(p) for p in files}
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    job = {k:os.getenv("SLURM_"+k) for k in ("JOB_ID","ARRAY_JOB_ID","ARRAY_TASK_ID",
            "JOB_PARTITION","JOB_QOS","JOB_NODELIST","JOB_NAME","RESTART_COUNT")}
    save(folder/"manifest.json", dict(schema=1, experiment=folder.parent.name, mode=mode,
         started=now(), first=first, count=count, state="started", slurm=job,
         git=rev, python=sys.version.split()[0], files=hashes,
         fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
         block_size=16, commits=4, dtype="bfloat16", seed=0,
         log=str(RESULTS/f"{job['JOB_NAME']}-{job['JOB_ID']}.log")))


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def validate_pair(path, index, task):
    batch = rows(path)
    if [r["index"] for r in batch] != list(cohort(index)):
        raise ValueError(f"Missing, unordered or duplicate indices in {path}")
    for r in batch:
        if r["task"] != task or not r["frames"] or r["base_grade"] not in (0,1):
            raise ValueError(f"Invalid task, reference or grade in {path}")
        seen = set()
        for t in r["trials"]:
            frame = r["frames"][t["step"]]
            if t["quarter"] in seen or t["quarter"] != frame["quarter"]:
                raise ValueError(f"Invalid sampled quarter in {path}")
            seen.add(t["quarter"])
            grades = t["grades"]
            if not {"position","b_self","context"} <= grades.keys() or any(g not in (0,1) for g in grades.values()):
                raise ValueError(f"Incomplete trial grades in {path}")
    return batch


def finish(folder, exit_code):
    path = folder/"manifest.json"
    record = json.loads(path.read_text())
    if record["state"] != "started":
        raise ValueError("Attempt already closed")
    record.update(ended=now(), exit_code=exit_code, state="failed" if exit_code else "complete")
    files = sorted(folder.glob("*.jsonl"))
    record["outputs"] = {p.name:digest(p) for p in files}
    try:
        if exit_code:
            return
        if record["mode"] == "pair":
            idx = int(record["slurm"]["ARRAY_TASK_ID"] or 0)
            if len(files) != 2:
                raise ValueError("Expected two task files")
            for task in TASKS:
                validate_pair(folder/f"pair-{idx}-{task}-{record['slurm']['JOB_ID']}.jsonl", idx, task)
        else:
            docs = [r["index"] if "index" in r else r["doc"] for f in files for r in rows(f)]
            if sorted(docs) != list(range(record["first"],record["first"]+record["count"])):
                raise ValueError("Unexpected prompt coverage")
    except Exception as err:
        record.update(state="invalid", error=str(err))
        raise
    finally:
        save(path,record)


def inventory(root):
    for p in sorted(root.glob("E*/*/manifest.json")):
        m = json.loads(p.read_text())
        print(f"{p.parent.relative_to(root)}  {m['mode']}  {m['state']}  start={m['first']} count={m['count']}")
    for p in sorted(root.glob("*.jsonl")):
        if p.name != "shared.jsonl":
            print(f"Legacy {p.name}  {sum(1 for _ in p.open())} rows, exit unknown")
    for idx in range(6):
        files = list(root.glob(f"**/pair-{idx}-*.jsonl"))
        print(f"Pair {idx}  " + (" ".join(p.name for p in sorted(files)) or "no local output"))


def summarize(root, scope, jobs):
    by_task = {t:[] for t in TASKS}
    sources, fingerprints = {}, set()
    for i in range(1 if scope=="first" else 6):
        matches = {}
        for p in root.glob(f"**/pair-{i}-*.jsonl"):
            match = PAIR.fullmatch(p.name)
            if not match:
                continue
            _, task, job = match.groups()
            if jobs and job not in jobs and p.parent.name not in jobs:
                continue
            if task in matches:
                raise ValueError(f"Multiple attempts for shard {i}. Select job IDs with --jobs.")
            matches[task] = (job,p)
        if set(matches) != set(TASKS) or len({v[0] for v in matches.values()}) != 1:
            raise ValueError(f"Need both tasks from one job for shard {i}")
        for task,(job,p) in matches.items():
            sha = digest(p)
            manifest = p.parent/"manifest.json"
            if p.parent != root:
                m = json.loads(manifest.read_text())
                if m["state"] != "complete" or m["outputs"].get(p.name) != sha:
                    raise ValueError(f"Unverified output {p}")
                fingerprints.add(m["fingerprint"])
            else:
                fingerprints.add("legacy-unknown")
            sources[str(p.relative_to(root))] = sha
            by_task[task].extend(validate_pair(p,i,task))
    if len(fingerprints-{"legacy-unknown"}) > 1:
        raise ValueError("Mixed source fingerprints. Review protocol and select compatible runs.")
    for task, records in by_task.items():
        for k in ("doc","prompt_hash"):
            if len({r[k] for r in records}) != len(records):
                raise ValueError(f"Duplicate {k} in {task}")
    return dict(scope=scope, created=now(), inputs=sources, source_versions=sorted(fingerprints),
                tasks={k:compare(v) for k,v in by_task.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", choices=["first","full"])
    parser.add_argument("--jobs", nargs="+", help="Individual job IDs or job-ID-rN folder names for retries")
    args = parser.parse_args()
    if not args.paired:
        inventory(RESULTS)
        return
    result = summarize(RESULTS,args.paired,args.jobs)
    folder = RESULTS/"reports"/"E02"
    folder.mkdir(parents=True,exist_ok=True)
    path = folder/f"{args.paired}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    save(path,result)
    print(path)
    if "legacy-unknown" in result["source_versions"]:
        print("Legacy input included. Check its job exit and code version manually.")
    for task, table in result["tasks"].items():
        print(task, "base correct",table["base_correct"],"/",table["prompts"])
        for key in ("position vs b_self / all","context vs position / distinct_context"):
            print(key,dict(table["paired"].get(key,{})) or "no eligible events")


if __name__ == "__main__":
    main()
