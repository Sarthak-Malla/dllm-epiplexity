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
    stem = f"{job['JOB_NAME']}-{job['JOB_ID']}"
    if os.getenv("CF_SPLIT_LOGS") == "1":
        logs = {key: str(ROOT.parent/".logs"/f"{stem}.{suffix}")
                for key, suffix in (("stdout", "out"), ("stderr", "err"))}
    else:
        # Slurm retains the old batch script for already submitted jobs.
        logs = {"log": str(RESULTS/f"{stem}.log")}
    settings = dict(block_size=16, commits=4)
    if mode in ("feedback-fit","feedback-eval"):
        from ..tasks.feedback import fingerprint
        settings = dict(protocol="E15-v1", block_size=16, commits="budgeted",
                        cohort_sha256=fingerprint())
        for model in ("llada","dream"):
            for path in (ROOT.parent/"dllm"/"pipelines"/model/"models").glob("*.py"):
                hashes[str(path.relative_to(ROOT.parent))] = digest(path)
    if mode in ("compatibility","dream","transfer"):
        from ..tasks.compatibility import fingerprint
        settings["cohort_sha256"] = fingerprint()
    if mode=="structure":
        from ..tasks.structure import fingerprint
        settings["cohort_sha256"] = fingerprint()
    if mode=="exposure":
        from ..tasks.exposure import fingerprint
        settings["cohort_sha256"] = fingerprint()
    if mode=="sensitivity":
        from ..decoding.sensitivity import GRID
        from ..tasks.sensitivity import COUNTS, indices
        settings = dict(grid=GRID, task_counts={t:len(indices(first,t)) for t in COUNTS})
    save(folder/"manifest.json", dict(schema=1, experiment=folder.parent.name, mode=mode,
         started=now(), first=first, count=count, state="started", slurm=job,
         git=rev, python=sys.version.split()[0], files=hashes,
         fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
         **settings, dtype="bfloat16", seed=1501 if mode.startswith("feedback-") else 0,
         **logs))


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
    if record["mode"].startswith("feedback-"):
        files.extend(p for p in (folder/"setup.json",folder/"bridge.pt") if p.is_file())
    record["outputs"] = {p.name:digest(p) for p in files}
    try:
        if exit_code:
            return
        if record["mode"].startswith("feedback-"):
            from .feedback import validate
            validate(folder,record)
        elif record["mode"] == "transfer":
            from .transfer import validate
            validate(folder,record)
        elif record["mode"] == "dream":
            from ..tasks.compatibility import COHORT, TASKS as dream_tasks, fingerprint
            data = json.loads(COHORT.read_text())
            sha = fingerprint()
            if (record["first"],record["count"],record["cohort_sha256"])!=(0,4,sha):
                raise ValueError("Unexpected Dream smoke inputs")
            if set(files)!={folder/f"{task}.jsonl" for task in dream_tasks}:
                raise ValueError("Missing Dream task outputs")
            for task in dream_tasks:
                for i,row in zip(range(4),rows(folder/f"{task}.jsonl"),strict=True):
                    if (row["index"],row["doc"],row["source"])!=(i,data[task][i]["doc"],sha):
                        raise ValueError("Unexpected Dream prompt")
                    if set(row["grades"])!={"native","dream_prefix"} or any(
                            g not in (0,1) for g in row["grades"].values()):
                        raise ValueError("Invalid Dream grade")
                    if row["fallback"] and row["answers"]["native"]!=row["answers"]["dream_prefix"]:
                        raise ValueError("Invalid Dream fallback")
        elif record["mode"] == "compatibility":
            from .collaboration import validate
            validate(folder,record)
        elif record["mode"] == "structure":
            from .structure import validate
            validate(folder,record)
        elif record["mode"] == "exposure":
            from .exposure import validate
            validate(folder,record)
        elif record["mode"] == "sensitivity":
            from .sensitivity import validate
            validate(folder,record)
        elif record["mode"] == "validation":
            from .validation import validate
            validate(folder, record)
        elif record["mode"] == "timing":
            from .timing import validate
            validate(folder, record)
        elif record["mode"] == "landscape":
            from .landscape import validate
            validate(folder, record)
        elif record["mode"] == "standalone-a":
            from .complement import evaluate
            summary = evaluate(folder)
            save(folder/"summary.json", summary)
            record["summary_sha256"] = digest(folder/"summary.json")
            for task, metrics in summary["tasks"].items():
                print(task, metrics["counts"], "oracle", metrics["oracle_correct"], "/", metrics["prompts"])
        elif record["mode"] == "pair":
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
