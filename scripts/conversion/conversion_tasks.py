"""Conversion test on MATH500, MBPP and HumanEval (CPU).

Run from the worktree root with Math-Verify on the path:
    export PYTHONPATH=$PWD/.cache/math_verify_0.9.0
    python scripts/conversion/conversion_tasks.py prepare TASK OUT.jsonl [--limit N]
    python scripts/conversion/conversion_tasks.py report TASK RUN_DIR [--reruns DIR]
TASK is math500, mbpp or humaneval. The policy is the GSM8K one in conversion.py.
Only the answer comparison and the hidden parts differ, as fixed in
experiments/conversion/README.md. Comparing code runs model-written programs.
"""

import argparse
import ast
import builtins
import doctest
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conversion  # noqa: E402
from conversion import PEER, load_fills, mcnemar, number, settle  # noqa: E402

EVAL_ROOT = Path("/home/juan.guevara/naruto/dllm-crosscheck")
sys.path.append(str(EVAL_ROOT / "scripts" / "tse" / "configs"))  # math500_answer_extraction
LOGS = Path("/home/juan.guevara/naruto/dllm-epiplexity/.logs")
MATH = EVAL_ROOT / ".logs" / "math500_5shot"
INPUTS = Path(__file__).resolve().parent / "inputs" / "humaneval.json"
FENCE = "```"
# base is the better single model. It gives the default answer and all reruns.
TASKS = {
    "math500": {"base": "dream", "passes": 256, "runs": {"llada": (MATH, "llada-535534"), "dream": (MATH, "dream-535533")},
                "stops": ("Problem:", "Solve the following math problem")},
    "mbpp": {"base": "dream", "passes": 256, "runs": {"llada": (LOGS, "*-465970"), "dream": (LOGS, "*-465971")}, "stops": ()},
    "humaneval": {"base": "llada", "passes": 384, "runs": {"llada": (LOGS, "*-466207"), "dream": (LOGS, "*-448915")},
                  "stops": ("\nclass", "\ndef", "\n#", "\nif", "\nprint")},
}
RERUNS = ("r1", "r2", "r3")

# Reads one program and its inputs, prints comparable outputs. It never sees expected outputs.
RUNNER = r"""
import json, os, resource, signal, sys
job = json.loads(sys.stdin.read())
out = os.dup(1)
null = os.open("/dev/null", os.O_RDWR)
for fd in (0, 1, 2):
    os.dup2(null, fd)
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
resource.setrlimit(resource.RLIMIT_AS, (1 << 32, 1 << 32))
signal.alarm(4)

def plain(x):
    if isinstance(x, (bool, int)):
        return repr(int(x))
    if isinstance(x, float):
        return repr(int(x)) if x.is_integer() else repr(round(x, 6))
    if type(x) in (list, tuple):
        return type(x).__name__ + "(" + ", ".join(map(plain, x)) + ")"
    if type(x) in (set, frozenset):
        return "set(" + ", ".join(sorted(map(plain, x))) + ")"
    if type(x) is dict:
        return "dict(" + ", ".join(sorted(plain(k) + ": " + plain(v) for k, v in x.items())) + ")"
    text = repr(x)
    if " at 0x" in text:
        raise TypeError("not comparable")
    return text

keys, space = [], {"__name__": "candidate"}
try:
    exec(job["program"], space)
except BaseException:
    keys = [None] * len(job["calls"])
else:
    for call in job["calls"]:
        try:
            keys.append(plain(eval(call, space)))
        except BaseException:
            keys.append(None)
os.write(out, json.dumps(keys).encode())
os._exit(0)
"""


def run_program(program: str, calls: list[str]) -> list[str] | None:
    """Outputs on every input, None where it crashes.

    A program that crashes or returns None on every input gave no answer.
    """
    if not program.strip() or not calls:
        return None
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=json.dumps({"program": program, "calls": calls}).encode(),
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=folder, timeout=8,
                                  env={"OPENBLAS_NUM_THREADS": "1", "PATH": os.environ.get("PATH", "")})
            keys = json.loads(done.stdout)
        except (subprocess.TimeoutExpired, ValueError):
            return None
    return keys if any(k not in (None, "None") for k in keys) else None


def input_of(source: str) -> str | None:
    """The tested call inside one example, without the expected value."""
    try:
        node = ast.parse(source.strip()).body[0]
    except (SyntaxError, IndexError):
        return None
    node = getattr(node, "test", None) or getattr(node, "value", None)

    def call(tree):
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)] if tree is not None else []
        # A tested function may share the name of a builtin, as in "assert sum(10, 15) == 6".
        return next((n for n in calls if not hasattr(builtins, n.func.id)), calls[0] if calls else None)

    if isinstance(node, ast.Compare):
        node = next((side for side in (node.left, *node.comparators) if call(side) is not None), None)
    found = call(node)
    if found is None:
        return None
    # Keep wrappers such as set(f(x)) or round(f(x), 2), but not ones that hold the expected value.
    wrapped = (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and not any(isinstance(n, ast.Compare) for n in ast.walk(node)))
    return ast.unparse(node if wrapped else found)


def inputs(task: str, doc: dict) -> list[str]:
    """Inputs printed in the prompt. Prose examples come from the reviewed file."""
    if task == "mbpp":
        found = map(input_of, doc["test_list"])
    else:
        listed = json.loads(INPUTS.read_text()).get(doc["task_id"])
        if listed:
            return listed["inputs"]
        prompt, name = doc["prompt"], doc["entry_point"]
        try:
            found = [input_of(e.source) for e in doctest.DocTestParser().get_examples(prompt.replace("\t", "    "))]
        except ValueError:
            found = []
        if not any(found):
            for match in re.finditer(re.escape(name) + r"\(", prompt):
                if prompt[: match.start()].endswith("def "):
                    continue
                end, depth = match.end(), 1
                while end < len(prompt) and depth:
                    depth += (prompt[end] in "([{") - (prompt[end] in ")]}")
                    end += 1
                found.append(input_of(prompt[match.start() : end]))
        # Drop symbolic examples such as tri(n - 1).
        found = [x for x in found if x and all(n.id == name or hasattr(builtins, n.id)
                                               for n in ast.walk(ast.parse(x)) if isinstance(n, ast.Name))]
    return list(dict.fromkeys(x for x in found if x))


def clean(task: str, text: str) -> str:
    """Stop where the original settings stop. Code also ends at its closing fence."""
    text = text.strip() if task == "math500" else text.lstrip("\n").split(FENCE)[0].rstrip()
    for stop in TASKS[task]["stops"]:
        text = text.split(stop)[0]
    return text


def header(task: str, doc: dict) -> str:
    """Code that comes before the generated text."""
    return doc["prompt"].rstrip("\n") + "\n" if task == "humaneval" else ""


def parse_math(text: str) -> list:
    from math_verify import parse

    try:
        return parse(text, parsing_timeout=1)
    except Exception:
        return []


def same_math(a: list, b: list) -> bool:
    from math_verify import verify

    try:
        return bool(a and b and (verify(a, b, timeout_seconds=1) or verify(b, a, timeout_seconds=1)))
    except Exception:
        return False


def label(job: tuple) -> list[int | None]:
    """Give texts with the same answer the same number. Unreadable answers get None."""
    task, before, calls, texts = job
    if task == "math500":
        keys, same = [parse_math(t) for t in texts], same_math
    else:
        keys, same = [run_program(before + t, calls) for t in texts], lambda a, b: a == b
    labels: list[int | None] = []
    for i, key in enumerate(keys):
        labels.append(next((labels[j] for j in range(i) if labels[j] is not None and same(keys[j], key)), i) if key else None)
    return labels


def mentions(text: str, answer: str) -> list[tuple[int, int]]:
    """Every place where a final answer is written, as LaTeX or as a number."""
    answer = answer.strip()
    if not answer or len(answer) > 100:
        return []
    parts = [re.escape(p) for p in re.sub(r"\\[dt]frac", r"\\frac", answer).split()]
    pattern = r"\s*".join(parts).replace(r"\\frac", r"\\[dt]?frac")
    before = r"(?<![A-Za-z0-9.\\])" if answer[0].isalnum() else ""
    after = r"(?![A-Za-z0-9]|\.\d)" if answer[-1].isalnum() else ""
    spans = [m.span() for m in re.finditer(before + pattern + after, text)]
    return spans + conversion.mentions(text, number(answer))


def returns(before: str, text: str) -> list[tuple[int, int]]:
    """The value of every return statement. Without one, the last line."""
    program, spans = before + text, []
    lines, starts = program.split("\n"), [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)

    def place(row, column):
        return starts[row - 1] + len(lines[row - 1].encode()[:column].decode()) - len(before)

    for node in ast.walk(ast.parse(program)):
        if isinstance(node, ast.Return) and node.value is not None:
            left = place(node.lineno, node.col_offset) + len("return")
            if left >= 0:
                spans.append((left, place(node.value.end_lineno, node.value.end_col_offset)))
    if not spans and text.strip():
        last = text.rstrip().rfind("\n") + 1
        spans = [(last + len(text[last:]) - len(text[last:].lstrip()), len(text.rstrip()))]
    return spans


def spans_of(task: str, before: str, text: str) -> list[tuple[int, int]]:
    """Merged character spans to hide. The last one starts the free slots."""
    if task == "math500":
        from math500_answer_extraction import extract_answer

        found = [extract_answer(text), *(x for x in parse_math(text) if isinstance(x, str))]
        spans = [span for answer in dict.fromkeys(found) for span in mentions(text, answer)]
    else:
        try:
            spans = returns(before, text)
        except (SyntaxError, ValueError):
            spans = []
    merged: list[tuple[int, int]] = []
    for left, right in sorted(spans):
        if merged and left < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def hide(text: str, spans: list, encode, ratio: float, slots: int, seed: str):
    """conversion.hide for spans that were found beforehand."""
    tokens, answer, start = [], [], 0
    for left, right in spans:
        tokens += encode(text[start:left]) if left > start else []
        if [left, right] != list(spans[-1]):
            piece = encode(text[left:right])
            answer += range(len(tokens), len(tokens) + len(piece))
            tokens += piece
        start = right
    others = sorted(set(range(len(tokens))) - set(answer))
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))
    hidden = set(answer) | set(rng.sample(others, round(ratio * len(others))))
    slots = max(slots, len(encode(text[spans[-1][0] :])) + 1)
    return tokens, sorted(hidden) + list(range(len(tokens), len(tokens) + slots)), len(tokens)


def read_run(task: str, folder: Path) -> dict:
    """Return {doc_id: hash, doc, text, prompt, right} for one lm-eval run."""
    files = list(folder.parent.glob(f"{folder.name}/samples_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one sample file in {folder}, found {len(files)}")
    run = {}
    with files[0].open() as handle:
        for line in handle:
            row = json.loads(line)
            # MBPP's filter drops programs without a closing fence. Compare what lm-eval grades.
            text = row["filtered_resps" if task == "mbpp" else "resps"][0]
            right = next((row[m] for m in ("pass_at_1", "pass@1") if m in row), None)
            run[row["doc_id"]] = {"hash": row["doc_hash"], "doc": row["doc"], "target": row["target"],
                                  "text": clean(task, text[0] if isinstance(text, list) else text),
                                  "prompt": row["arguments"]["gen_args_0"]["arg_0"], "right": None if right is None else bool(float(right))}
    return run


def run_seconds(folder: Path) -> float:
    """Mean wall time per question of one lm-eval run, model loading included."""
    saved = json.loads(max(folder.parent.glob(f"{folder.name}/results_*.json")).read_text())
    count = next(iter(saved["n-samples"].values()))["effective"]
    return float(saved["total_evaluation_time_seconds"]) / count


def load_clock(task: str, folder: Path, reruns: Path | None) -> dict | None:
    """Wall seconds by run name and by (doc_id, draft, filler). None without refill times."""
    clock = {name: run_seconds(place / job) for name, (place, job) in TASKS[task]["runs"].items()}
    clock |= {name: run_seconds(reruns / name) for name in RERUNS} if reruns else {}
    for filler in PEER:
        path = folder / f"{filler}.times.jsonl"
        if not path.exists():
            return None
        for row in map(json.loads, path.open()):
            clock[row["doc_id"], row["draft"], filler] = row["seconds"]
    return clock


def grade(job: tuple) -> bool:
    """Math-Verify against the reference answer. Code keeps lm-eval's own result."""
    target, text = job
    return same_math(parse_math(r"\boxed{" + target + "}"), parse_math(text))


def every(function, jobs: list) -> list:
    with Pool(max(1, min(32, len(os.sched_getaffinity(0)) // 2))) as pool:
        return pool.map(function, jobs, chunksize=4)


def prepare(task: str, limit: int | None) -> list[dict]:
    """One row per question. With a limit, keep only the first N disputes."""
    runs = {name: read_run(task, folder / job) for name, (folder, job) in TASKS[task]["runs"].items()}
    if {d: r["hash"] for d, r in runs["llada"].items()} != {d: r["hash"] for d, r in runs["dream"].items()}:
        raise ValueError("Runs cover different questions")
    if task == "math500":
        for run in runs.values():
            for record, right in zip(run.values(), every(grade, [(r["target"], r["text"]) for r in run.values()])):
                record["right"] = right
    docs = sorted(runs["llada"])
    context = {d: (header(task, runs["llada"][d]["doc"]), [] if task == "math500" else inputs(task, runs["llada"][d]["doc"])) for d in docs}
    labels = every(label, [(task, *context[d], [runs[n][d]["text"] for n in PEER]) for d in docs])
    rows = []
    for doc, ids in zip(docs, labels):
        dispute = ids[0] is None or ids[0] != ids[1]
        if limit is not None and not dispute:
            continue
        drafts = {}
        for name, key in zip(PEER, ids):
            text = runs[name][doc]["text"]
            spans = spans_of(task, context[doc][0], text) if dispute and key is not None else []
            drafts[name] = {"text": text, "right": runs[name][doc]["right"], "spans": spans, "usable": bool(spans)}
        rows.append({"doc_id": doc, "task": task, "hash": runs["llada"][doc]["hash"], "dispute": dispute, "before": context[doc][0],
                     "calls": context[doc][1], "target": runs["llada"][doc]["target"] if task == "math500" else None,
                     "prompts": {n: runs[n][doc]["prompt"] for n in PEER} if dispute else {}, "drafts": drafts})
        if limit is not None and len(rows) == limit:
            break
    return rows


def decide(ids: dict, base: str) -> dict:
    """The policy of conversion.convert, returning which run supplies the answer.

    ids holds answer numbers: each draft by model name, its refill as "on llada" and
    "on dream", and the first rerun as "r1". A final answer is always a graded run.
    """
    won = [n for n in PEER if ids[n] is not None and ids[f"on {n}"] == ids[n]]
    if len(won) == 1:
        return {"alone": won[0], "full": won[0], "won": won, "fresh": False}
    fresh, full = ids.get("r1"), base
    if fresh is not None and fresh in [ids[k] for k in ids if k not in RERUNS]:
        full = next((n for n in PEER if ids[n] == fresh), "r1")
    return {"alone": base, "full": full, "won": won, "fresh": True}


def report(task: str, rows: list[dict], fills: dict, reruns: dict, clock: dict | None = None) -> dict:
    """fills is keyed by (doc_id, draft, filler), reruns by name then doc_id. clock is from load_clock."""
    base, cost = TASKS[task]["base"], TASKS[task]["passes"]
    if reruns and task == "math500":
        for run in reruns.values():
            for record, right in zip(run.values(), every(grade, [(r["target"], r["text"]) for r in run.values()])):
                record["right"] = right
    names, texts = [], []
    for row in rows:
        entry = {n: row["drafts"][n]["text"] for n in PEER}
        for draft in PEER:
            for filler in PEER:
                if row["dispute"] and row["drafts"][draft]["usable"]:
                    entry[draft, filler] = clean(task, fills[row["doc_id"], draft, filler]["text"])
        for name, run in reruns.items():
            if run[row["doc_id"]]["hash"] != row["hash"]:
                raise ValueError(f"{name}: question {row['doc_id']} differs")
            entry[name] = run[row["doc_id"]]["text"]
        names.append(list(entry))
        texts.append((task, row["before"], row["calls"], list(entry.values())))
    picks: dict = {}
    outcomes = {"peer": {}, "self": {}}
    for row, keys, numbers in zip(rows, names, every(label, texts)):
        ids = dict(zip(keys, numbers))
        right = {n: row["drafts"][n]["right"] for n in PEER} | {n: run[row["doc_id"]]["right"] for n, run in reruns.items()}

        def add(name, correct, passes, parts):
            seconds = sum(clock[part] for part in parts) if clock else 0.0
            picks.setdefault(name, []).append((bool(correct), passes, seconds))

        for name in PEER:
            add(name, right[name], cost, [name])
        add("either_draft_right", right["llada"] or right["dream"], 2 * cost, PEER)
        chains = {"two_reruns": (base, PEER[base], "r1", "r2"), "self_vote": (base, *RERUNS)}
        for name, chain in chains.items() if len(reruns) == len(RERUNS) else ():
            index, used = settle([ids[n] for n in chain])
            add(name, right[chain[index]], used * cost, chain[:used])
        for kind in outcomes:
            if not row["dispute"]:
                chosen, extra, parts = {"alone": base, "full": base, "fresh": False}, 0, [*PEER]
            else:
                pairs = {n: (n, PEER[n] if kind == "peer" else n) for n in PEER}
                used = {k: ids[k] for k in (*PEER, *reruns)} | {f"on {n}": ids.get(pairs[n]) for n in PEER}
                chosen = decide(used, base)
                refills = [(row["doc_id"], *pairs[n]) for n in PEER if pairs[n] in ids]
                extra, parts = sum(fills[key]["passes"] for key in refills), [*PEER, *refills]
                word = {0: "neither", 2: "both"}.get(len(chosen["won"])) or f"only {chosen['won'][0]}'s draft"
                tally = outcomes[kind].setdefault(word, {"questions": 0, "llada_right": 0, "dream_right": 0})
                tally["questions"] += 1
                for n in PEER:
                    tally[f"{n}_right"] += bool(right[n])
            add(f"{kind}_alone", right[chosen["alone"]], 2 * cost + extra, parts)
            if reruns:
                add(f"{kind}_full", right[chosen["full"]], 2 * cost + extra + cost * chosen["fresh"], parts + ["r1"] * chosen["fresh"])

    def compare(new, old):
        fixes = sum(a[0] and not b[0] for a, b in zip(picks[new], picks[old]))
        breaks = sum(b[0] and not a[0] for a, b in zip(picks[new], picks[old]))
        return {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)}

    pairs = [("peer_alone", base), ("peer_alone", "self_alone"), ("peer_full", base), ("peer_full", "two_reruns"),
             ("peer_full", "self_vote"), ("peer_full", "self_full")]
    out = {"task": task, "base": base, "questions": len(rows), "disputes": sum(r["dispute"] for r in rows), "reruns": sorted(reruns),
           "methods": {n: {"correct": sum(x[0] for x in v), "passes": round(sum(x[1] for x in v) / len(v), 1),
                           "gpu_hours": round(sum(x[2] for x in v) / 3600, 2) if clock else None} for n, v in picks.items()},
           "outcomes": outcomes, "tests": {f"{a} vs {b}": compare(a, b) for a, b in pairs if a in picks and b in picks}}
    if len(reruns) == len(RERUNS):
        def better(old):
            test = out["tests"][f"peer_full vs {old}"]
            return test["fixes"] > test["breaks"] and test["p"] < 0.05

        spent = {n: m["passes"] for n, m in out["methods"].items()}
        out["pass_beats_reruns"] = all(better(n) and spent["peer_full"] <= 1.1 * spent[n] for n in ("two_reruns", "self_vote"))
        out["pass_peer_needed"] = better("self_full")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare")
    first.add_argument("task", choices=TASKS)
    first.add_argument("out", type=Path)
    first.add_argument("--limit", type=int)
    second = commands.add_parser("report")
    second.add_argument("task", choices=TASKS)
    second.add_argument("folder", type=Path)
    second.add_argument("--reruns", type=Path, help="Folder with r1, r2 and r3 from reruns.slurm.sh")
    args = parser.parse_args()
    if args.command == "prepare":
        rows = prepare(args.task, args.limit)
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        usable = sum(d["usable"] for r in rows for d in r["drafts"].values())
        print(f"{args.task}: {len(rows)} questions, {sum(r['dispute'] for r in rows)} disputes, {usable} drafts to refill")
        return
    rows = [json.loads(line) for line in (args.folder / "candidates.jsonl").open()]
    reruns = {n: read_run(args.task, args.reruns / n) for n in RERUNS} if args.reruns else {}
    result = report(args.task, rows, load_fills(args.folder), reruns, load_clock(args.task, args.folder, args.reruns))
    (args.folder / ("report.json" if reruns else "report_no_reruns.json")).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
