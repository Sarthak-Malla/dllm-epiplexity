"""Question sets for the rewrite experiments: load, clean, hide, match and grade (CPU).

Check the saved drafts of one set from the worktree root:
    export PYTHONPATH=$PWD:$PWD/.cache/math_verify_0.9.0
    python scripts/rewrite/tasks.py gsm8k
A set needs a kind. A kind says what to hide (answer_spans), when two answers match
and which are right (judge). Matching never looks at the reference answer.
Matching and grading code runs model-written programs.
"""

import hashlib
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "scripts" / "conversion"))
import conversion  # noqa: E402
import conversion_tasks as ct  # noqa: E402
from conversion import PEER, cut, number  # noqa: E402, F401
from mask import draw  # noqa: E402

SAVED = Path("/home/juan.guevara/naruto/dllm-epiplexity/.logs")
CROSS = Path("/home/juan.guevara/naruto/dllm-crosscheck/.logs")
RUNS = ROOT / ".logs" / "rewrite" / "drafts"  # Written by generate.py as SET/MODEL/vN.
MODELS = tuple(PEER)
FENCE = ct.FENCE
VARIANTS = 4

# base is the stronger single model, known from earlier scores. It writes the draft of the main arm.
# passes is the cost of one draft. saved lists finished runs in variant order. legacy names the earlier rewrites.
SETS = {
    "gsm8k": {"kind": "number", "size": 1319, "base": "llada", "passes": {"llada": 64, "dream": 64}, "legacy": "gsm8k",
              "saved": {"llada": [(SAVED, "*-437570"), *((CROSS / "gsm8k_votes/llada-535588", f"p{v}") for v in (2, 3, 4))],
                        "dream": [(SAVED, "*-437571"), *((CROSS / "gsm8k_votes/dream-535589", f"p{v}") for v in (2, 3, 4))]}},
    "math500": {"kind": "math", "size": 500, "base": "dream", "passes": {"llada": 256, "dream": 256}, "legacy": "math500",
                "saved": {"llada": [(CROSS / "math500_5shot", "llada-535534")], "dream": [(CROSS / "math500_5shot", "dream-535533")]}},
    "mbpp": {"kind": "code", "size": 500, "base": "dream", "passes": {"llada": 256, "dream": 256}, "legacy": "mbpp",
             "saved": {"llada": [(SAVED, "*-465970")], "dream": [(SAVED, "*-465971")]}},
    "humaneval": {"kind": "code", "size": 164, "base": "llada", "passes": {"llada": 384, "dream": 384}, "legacy": "humaneval",
                  "saved": {"llada": [(SAVED, "*-466207")], "dream": [(SAVED, "*-448915")]}},
    # Code at the settings of examples/{llada,dream}/eval.sh.
    "humaneval_readme": {"kind": "code", "size": 164, "base": "dream", "passes": {"llada": 512, "dream": 768}},
    "mbpp_readme": {"kind": "code", "size": 500, "base": "dream", "passes": {"llada": 256, "dream": 1024}},
    # Unused questions, frozen by freeze.py. Run once, after everything else is fixed.
    "gsm8k_fresh": {"kind": "number", "size": 800, "base": "llada", "passes": {"llada": 64, "dream": 64}},
    "math_fresh": {"kind": "math", "size": 500, "base": "dream", "passes": {"llada": 256, "dream": 256}},
    "mbpp_fresh": {"kind": "code", "size": 464, "base": "dream", "passes": {"llada": 256, "dream": 1024}},
    "bbh": {"kind": "choice", "size": 540, "base": "dream", "passes": {"llada": 128, "dream": 128}},
}


def folders(name: str, model: str) -> dict[int, Path]:
    """Finished runs of one model, by prompt variant. Variant 1 is the draft."""
    found = {}
    for v, (place, pattern) in enumerate(SETS[name].get("saved", {}).get(model, []), 1):
        matches = list(place.glob(pattern))
        if len(matches) != 1:
            raise ValueError(f"Expected one folder for {place}/{pattern}, found {len(matches)}")
        found[v] = matches[0]
    for v in range(1, VARIANTS + 1):
        if (RUNS / name / model / f"v{v}" / "done").exists():
            found.setdefault(v, RUNS / name / model / f"v{v}")
    return found


def read_folder(folder: Path) -> dict:
    """{doc_hash: sample}. A run may be split over several sample files."""
    run = {}
    for path in sorted(folder.rglob("samples_*.jsonl")):
        with path.open() as handle:
            for row in map(json.loads, handle):
                if row["doc_hash"] in run:
                    raise ValueError(f"Repeated question {row['doc_id']} in {folder}")
                run[row["doc_hash"]] = row
    return run


def own_format(name: str) -> bool:
    """README HumanEval answers may restate the function, so the prompt stops at the code fence."""
    return name == "humaneval_readme"


def clean(name: str, text: str) -> str:
    """Cut a draft or a rewrite where the original generation settings stop."""
    kind = SETS[name]["kind"]
    if kind in ("number", "choice"):
        return cut(text).strip()
    return ct.clean("math500" if kind == "math" else "humaneval" if name == "humaneval" else "mbpp", text)


def draft_of(name: str, sample: dict) -> dict:
    """text is what may be rewritten. lead is code that stays visible before it, head is that code for running."""
    raw, kept = sample["resps"][0][0], sample["filtered_resps"][0]
    doc, lead, head = sample["doc"], "", ""
    if name.startswith("mbpp"):
        text = kept[0] if isinstance(kept, list) else kept  # lm-eval grades the extracted code.
    elif own_format(name):
        text = raw.split(FENCE + "python\n", 1)[-1].split(FENCE)[0]
        if not re.search(rf"^\s*def {re.escape(doc['entry_point'])}\b", text, re.M):
            lead = head = doc["prompt"].rstrip("\n") + "\n"
    else:
        text = raw
        if SETS[name]["kind"] == "code":
            head = doc["prompt"].rstrip("\n") + "\n"  # Already at the end of the saved prompt.
    return {"text": clean(name, text), "lead": lead, "head": head}


def prompt_of(name: str, sample: dict) -> str:
    """The model's own prompt. Code starts on a new line inside an open fence."""
    prompt = sample["arguments"]["gen_args_0"]["arg_0"]
    if own_format(name):
        before, fence, _ = prompt.rpartition(FENCE + "python")
        return (before + fence if fence else prompt + FENCE + "python") + "\n"
    return prompt + "\n" if SETS[name]["kind"] == "code" and not prompt.endswith("\n") else prompt


def target_of(name: str, sample: dict):
    """Reference answer, or the tests of a code question."""
    kind = SETS[name]["kind"]
    return number(sample["target"].split("####")[-1]) if kind == "number" else sample["target"]


def load_set(name: str, limit: int | None = None) -> list[dict]:
    """One row per question with both models' prompts and drafts."""
    # Import the slow lm-eval helpers once, before any worker process starts.
    if SETS[name]["kind"] == "math":
        import math500_answer_extraction  # noqa: F401
    elif own_format(name):
        import lm_eval.tasks.humaneval.sanitize_utils  # noqa: F401
    runs = {m: read_folder(folders(name, m)[1]) for m in MODELS}
    if runs["llada"].keys() != runs["dream"].keys() or len(runs["llada"]) != SETS[name]["size"]:
        raise ValueError(f"{name}: runs cover {[len(r) for r in runs.values()]} questions, expected {SETS[name]['size']}")
    rows = []
    for key, sample in sorted(runs["llada"].items(), key=lambda item: item[1]["doc_id"])[:limit]:
        doc, both = sample["doc"], {m: runs[m][key] for m in MODELS}
        kind = SETS[name]["kind"]
        rows.append({
            "doc_id": sample["doc_id"], "hash": key, "set": name, "entry": doc.get("entry_point"),
            "before": doc.get("prompt", "") if own_format(name) else "",
            "calls": ct.inputs("humaneval" if "entry_point" in doc else "mbpp", doc) if kind == "code" else [],
            "target": target_of(name, sample), "prompts": {m: prompt_of(name, s) for m, s in both.items()},
            "drafts": {m: draft_of(name, s) for m, s in both.items()}})
    return rows


def choice(text: str) -> str | None:
    """The phrase after the last "answer is", as in the BBH examples."""
    found = re.findall(r"answer is:?[ \t]*([^\n]+)", text)
    if not found:
        return None
    letter = re.match(r"\([A-Z]\)", found[-1].strip())
    return letter[0] if letter else " ".join(found[-1].split()).rstrip(".").strip(" *`\"'") or None


def answer_spans(name: str, draft: dict) -> list[tuple[int, int]]:
    """Every place that states the final answer. Empty when no answer can be read."""
    kind, text = SETS[name]["kind"], draft["text"]
    if kind == "number":
        return conversion.mentions(text, conversion.extract(text))
    if kind == "choice":
        answer = choice(text)
        return sorted(set(ct.mentions(text, answer))) if answer else []
    return ct.spans_of("math500" if kind == "math" else "mbpp", draft["head"], text)


def program_of(row: dict, draft: dict) -> str:
    """The program that lm-eval would grade.

    Its README HumanEval task keeps only code that the asked function needs. HumanEval/50 is tested
    with a helper from the prompt, so there it fails for every answer. This is kept to match lm-eval.
    """
    if not own_format(row["set"]):
        return draft["head"] + draft["text"]
    from lm_eval.tasks.humaneval.sanitize_utils import sanitize

    return sanitize(row["before"] + "\n" + draft["text"], row["entry"])


@lru_cache(maxsize=4096)
def run(program: str, calls: tuple[str, ...]) -> tuple | None:
    """Outputs of a program on its inputs. Each worker remembers them, so a program never disagrees with itself."""
    keys = ct.run_program(program, list(calls))
    return tuple(keys) if keys else None


def passes_tests(program: str, tests: str) -> bool:
    return run(f"{program}\n{tests}\n__passed = lambda: 1\n", ("__passed()",)) is not None


def judge(row: dict, drafts: list[dict]) -> list[tuple[int | None, bool]]:
    """(answer number, right) per text. Equal answers share a number and an unreadable answer gets None."""
    kind, texts = SETS[row["set"]]["kind"], [d["text"] for d in drafts]
    if kind == "math":
        return list(zip(ct.label(("math500", "", [], texts)), [ct.grade((row["target"], t)) for t in texts]))
    if kind == "code":
        programs = [program_of(row, d) for d in drafts]
        keys, right = [run(p, tuple(row["calls"])) for p in programs], [passes_tests(p, row["target"]) for p in programs]
    else:
        keys = [conversion.extract(t) if kind == "number" else choice(t) for t in texts]
        gold = row["target"] if kind == "number" else choice("answer is " + row["target"])
        right = [k is not None and k == gold for k in keys]
    return [(None if k is None else keys.index(k), r) for k, r in zip(keys, right)]


def judge_job(job: tuple) -> list[tuple[int | None, bool]]:
    return judge(*job)


def make_job(row: dict, draft: dict, ratio: float, seed: str) -> dict:
    """One rewrite in the row format of refill.py. Equal drafts with equal hidden words get the same id."""
    mask = draw(draft["text"], answer_spans(row["set"], draft), ratio, seed)
    name = hashlib.sha256(json.dumps([draft["lead"], draft["text"], mask["pieces"], mask["end"]]).encode()).hexdigest()[:16]
    return {"doc_id": f"{row['doc_id']}-{name}", "dispute": True, "prompts": row["prompts"],
            "drafts": {"text": {"lead": draft["lead"], "text": draft["text"], "mask": mask, "usable": True}}}


def write_jobs(path: Path, jobs: dict[str, dict]) -> None:
    """Write through a temporary file, so an interrupted write is never read."""
    path.with_suffix(".tmp").write_text("".join(json.dumps(job) + "\n" for job in jobs.values()))
    path.with_suffix(".tmp").rename(path)


def read_fills(path: Path) -> dict[str, dict]:
    """{job id: rewrite} with its decoding seconds, from the output of fill.py."""
    fills = {r["doc_id"]: {**r, "seconds": 0.0} for r in map(json.loads, path.open())}
    for line in path.with_suffix(".times.jsonl").open():
        try:
            timed = json.loads(line)
        except ValueError:  # An interrupted job can leave half a line. Only the time of that rewrite is lost.
            continue
        if timed["doc_id"] in fills:
            fills[timed["doc_id"]]["seconds"] = timed["seconds"]
    return fills


def main():
    name = sys.argv[1]
    rows = load_set(name)
    judged = ct.every(judge_job, [(r, [r["drafts"][m] for m in MODELS]) for r in rows])
    saved = {m: read_folder(folders(name, m)[1]) for m in MODELS}
    out = {"set": name, "questions": len(rows), "agree": sum(a[0] is not None and a[0] == b[0] for a, b in judged)}
    for i, m in enumerate(MODELS):
        ours = [pair[i][1] for pair in judged]
        graded = [next((bool(float(v)) for k, v in saved[m][r["hash"]].items() if k.startswith("pass")), None) for r in rows]
        out[m] = {"right": sum(ours), "no_answer": sum(pair[i][0] is None for pair in judged),
                  "nothing_to_hide": sum(not answer_spans(name, r["drafts"][m]) for r in rows),
                  "differs_from_lm_eval": [r["doc_id"] for r, a, b in zip(rows, ours, graded) if b is not None and a != b]}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
