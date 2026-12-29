"""Collect saved LLaDA, Dream and fused answers into one graded file (CPU only).

Run from the worktree root:
    python scripts/crosscheck/candidates.py OUT.jsonl [--limit N]
"""

import argparse
import json
import re
from pathlib import Path

RUNS = Path("/home/juan.guevara/naruto/dllm-epiplexity/.logs")
MATH_RESCORE = RUNS / "math500_rescored_448925_448829_452344_451490.jsonl"
# HumanEval uses the LLaDA run with early-stop suppression, its fair baseline.
JOBS = {
    "gsm8k": {"llada": "437570", "dream": "437571", "fused_l": "446637", "fused_d": "446636"},
    "math500": {"llada": "448925", "dream": "448829", "fused_l": "452344", "fused_d": "451490"},
    "mbpp": {"llada": "465970", "dream": "465971", "fused_l": "465972", "fused_d": "470123"},
    "humaneval": {"llada": "466207", "dream": "448915", "fused_l": "451585", "fused_d": "451680"},
}
GRADES = ("exact_match", "pass@1", "pass_at_1")
CODE = "```python"


def normalize(answer: str) -> str:
    """Drop outer blank lines but keep the first line's indentation."""
    return re.sub(r"^(?:[ \t]*\n)+", "", answer).rstrip()


def number(text) -> float | None:
    try:
        return float(str(text).replace("$", "").replace(",", "").strip().rstrip("."))
    except ValueError:
        return None


def null_prompt(prompt: str) -> str:
    """Empty the user turn, keeping the chat wrapper and any code-fence opening."""
    if "<|start_header_id|>" in prompt:
        user, end = "<|start_header_id|>user<|end_header_id|>\n\n", "<|eot_id|>"
        assistant = "<|start_header_id|>assistant<|end_header_id|>\n\n"
    else:
        user, end = "<|im_start|>user\n", "<|im_end|>"
        assistant = "<|im_start|>assistant\n"
    if prompt.count(user) != 1 or prompt.count(assistant) != 1:
        raise ValueError("Expected exactly one user and one assistant turn")
    start = prompt.index(user) + len(user)
    tail = prompt.index(assistant) + len(assistant)
    prefill = prompt[tail:]
    if prefill:
        if CODE not in prefill:
            raise ValueError("Unexpected assistant prefill")
        cut = prefill.index(CODE) + len(CODE)
        newlines = re.match(r"\n*", prefill[cut:]).group()
        prefill = prefill[:cut] + newlines[:1]
    return prompt[:start] + end + prompt[prompt.index(end, start) + len(end) : tail] + prefill


def grade(task: str, row: dict) -> int:
    if task == "gsm8k":
        # The harness rejects forms such as "$64." for 64, so compare numbers.
        guess = row["filtered_resps"][0]
        guess = number(guess[0] if isinstance(guess, list) else guess)
        return int(guess is not None and guess == number(row["target"].split("####")[-1]))
    return int(float(next(row[key] for key in GRADES if key in row)) > 0)


def read_run(job: str):
    files = list(RUNS.glob(f"*-{job}/samples_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one sample file for job {job}, found {len(files)}")
    with files[0].open() as handle:
        for line in handle:
            yield json.loads(line)


def math_verify_grades() -> dict:
    """The rescoring file lists only rows whose grade was reviewed."""
    grades = {}
    with MATH_RESCORE.open() as handle:
        for line in handle:
            row = json.loads(line)
            if "doc_id" in row:
                grades[row["run"].rsplit("-", 1)[1], row["doc_id"]] = int(row["math_verify"])
    return grades


def collect(task: str, limit: int | None, rescored: dict):
    docs, prompts = {}, {}
    for source, job in JOBS[task].items():
        for row in read_run(job):
            doc = row["doc_id"]
            if limit is not None and doc >= limit:
                continue
            response = row["resps"][0]
            answer = response[0] if isinstance(response, list) else response
            correct = grade(task, row)
            if task == "math500":
                correct = rescored.get((job, doc), correct)
            entry = docs.setdefault(doc, {"task": task, "doc_id": doc, "answers": {}, "hash": row["doc_hash"]})
            if entry["hash"] != row["doc_hash"]:
                raise ValueError(f"{task} {doc}: document mismatch in job {job}")
            entry["answers"][source] = {"text": normalize(answer), "correct": correct}
            if source in ("llada", "dream"):
                prompts[doc, source] = row["arguments"]["gen_args_0"]["arg_0"]
    for doc, entry in sorted(docs.items()):
        if len(entry["answers"]) != len(JOBS[task]):
            raise ValueError(f"{task} {doc}: missing answers")
        entry["prompts"] = {name: prompts[doc, name] for name in ("llada", "dream")}
        entry["null_prompts"] = {k: null_prompt(v) for k, v in entry["prompts"].items()}
        yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rescored = math_verify_grades()
    with args.out.open("w") as handle:
        for task in JOBS:
            totals, count = {}, 0
            for entry in collect(task, args.limit, rescored):
                handle.write(json.dumps(entry) + "\n")
                count += 1
                for name, answer in entry["answers"].items():
                    totals[name] = totals.get(name, 0) + answer["correct"]
            print(task, count, totals, flush=True)


if __name__ == "__main__":
    main()
