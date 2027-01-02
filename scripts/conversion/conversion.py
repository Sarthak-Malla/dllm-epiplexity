"""Conversion test: when two models disagree, trust the draft that converts the other (CPU).

Run from the worktree root:
    python scripts/conversion/conversion.py prepare OUT.jsonl [--limit N]
    python scripts/conversion/conversion.py report RUN_DIR
prepare collects saved GSM8K answers. report reads RUN_DIR/candidates.jsonl and the
refills written by refill.py. Rules are fixed in experiments/conversion/README.md.
"""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "referee"))
from referee import mcnemar, number, settle  # noqa: E402

RUNS = Path("/home/juan.guevara/naruto/dllm-epiplexity/.logs")
JOBS = {"llada": "437570", "dream": "437571"}
# Saved reruns. L16 is the same LLaDA with "Solve step by step." and breaks ties.
# L256 adds one 256-token block to that. B16 is LLaDA-1.5, a third model.
RERUNS = ("L16", "L256", "B16")
SAVED = ROOT / "experiments" / "referee" / "analysis" / "gsm8k_harness.json"
PEER = {"llada": "dream", "dream": "llada"}
RUN_PASSES = 64
STOPS = ("Q:", "</s>", "<|im_end|>")


def extract(text: str) -> float | None:
    """The gsm8k_cot flexible-extract rule: the last number in the text."""
    found = re.findall(r"(-?[$0-9.,]{2,})|(-?[0-9]+)", text)
    return number(next(part for part in found[-1] if part).strip()) if found else None


def cut(text: str) -> str:
    """Stop where the original generation settings stop."""
    for stop in STOPS:
        text = text.split(stop)[0]
    return text


def mentions(text: str, key: float | None) -> list[tuple[int, int]]:
    """Character spans of every number equal to the final answer."""
    if key is None:
        return []
    return [m.span() for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", text) if number(m.group()) == abs(key)]


def hide(text: str, key: float, encode, ratio: float, tail: int, seed: str):
    """Return (tokens, hidden positions, tail start) for one draft.

    Every mention of the final answer is hidden, plus a random share of the other
    tokens. From the last mention on, the text is replaced by free slots so that
    the other model can write an answer of any length.
    """
    spans = mentions(text, key)
    if not spans:
        raise ValueError("The final answer does not appear in the draft")
    tokens, answer, start = [], [], 0
    for left, right in spans:
        tokens += encode(text[start:left]) if left > start else []
        if (left, right) != spans[-1]:
            piece = encode(text[left:right])
            answer += range(len(tokens), len(tokens) + len(piece))
            tokens += piece
        start = right
    others = sorted(set(range(len(tokens))) - set(answer))
    rng = random.Random(int(hashlib.sha256(seed.encode()).hexdigest(), 16))
    hidden = set(answer) | set(rng.sample(others, round(ratio * len(others))))
    slots = max(tail, len(encode(text[spans[-1][0] :])) + 1)
    return tokens, sorted(hidden) + list(range(len(tokens), len(tokens) + slots)), len(tokens)


def read_run(job: str) -> dict:
    files = list(RUNS.glob(f"*-{job}/samples_*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"Expected one sample file for job {job}, found {len(files)}")
    run = {}
    with files[0].open() as handle:
        for line in handle:
            row = json.loads(line)
            guess = row["filtered_resps"][0]
            run[row["doc_id"]] = {
                "hash": row["doc_hash"], "text": row["resps"][0][0].strip(), "key": number(guess),
                "gold": number(row["target"].split("####")[-1]), "prompt": row["arguments"]["gen_args_0"]["arg_0"]}
    return run


def prepare(limit: int | None) -> list[dict]:
    """One row per question. With a limit, keep only the first N disputes."""
    runs, saved = {name: read_run(job) for name, job in JOBS.items()}, json.loads(SAVED.read_text())
    if runs["llada"].keys() != runs["dream"].keys():
        raise ValueError("Runs cover different questions")
    rows = []
    for doc, a in sorted(runs["llada"].items()):
        b = runs["dream"][doc]
        if a["hash"] != b["hash"] or a["gold"] != saved["L16"][str(doc)][1]:
            raise ValueError(f"Question {doc} differs between runs")
        dispute = a["key"] is None or a["key"] != b["key"]
        if limit is not None and not dispute:
            continue
        rows.append({
            "doc_id": doc, "gold": a["gold"], "dispute": dispute,
            "prompts": {"llada": a["prompt"], "dream": b["prompt"]} if dispute else {},
            "drafts": {n: {"text": r["text"] if dispute else "", "key": r["key"],
                           "usable": dispute and bool(mentions(r["text"], r["key"]))} for n, r in (("llada", a), ("dream", b))},
            "reruns": [saved[name][str(doc)][0] for name in RERUNS]})
        if limit is not None and len(rows) == limit:
            break
    return rows


def convert(row: dict, fills: dict) -> dict:
    """Apply the policy to one dispute. fills maps each draft to its refilled answer.

    A draft converts when the refill reproduces its final answer. If exactly one
    draft converts, it wins. Otherwise a fresh run decides, but only by repeating
    an earlier answer. The default is LLaDA's own answer.
    """
    keys = {name: draft["key"] for name, draft in row["drafts"].items()}
    won = [n for n in PEER if keys[n] is not None and fills[n]["key"] == keys[n]]
    passes = 2 * RUN_PASSES + sum(f["passes"] for f in fills.values())
    if len(won) == 1:
        return {"alone": keys[won[0]], "full": keys[won[0]], "alone_passes": passes, "full_passes": passes, "won": won}
    fresh = row["reruns"][0]
    earlier = [*keys.values(), *(f["key"] for f in fills.values())]
    full = fresh if fresh is not None and fresh in earlier else keys["llada"]
    return {"alone": keys["llada"], "full": full, "alone_passes": passes, "full_passes": passes + RUN_PASSES, "won": won}


def load_fills(folder: Path) -> dict:
    """Return {(doc_id, draft, filler): refill}."""
    fills = {}
    for filler in PEER:
        with (folder / f"{filler}.jsonl").open() as handle:
            for line in handle:
                row = json.loads(line)
                fills[row["doc_id"], row["draft"], filler] = row
    return fills


def report(rows: list[dict], fills: dict) -> dict:
    empty = {"key": None, "passes": 0}  # A draft without a readable answer is never refilled.
    picks: dict = {}
    outcomes = {"peer": {}, "self": {}}

    def add(name, row, key, passes):
        picks.setdefault(name, []).append((key is not None and key == row["gold"], passes))

    for row in rows:
        keys = [row["drafts"]["llada"]["key"], row["drafts"]["dream"]["key"], *row["reruns"]]
        add("llada", row, keys[0], RUN_PASSES)
        add("dream", row, keys[1], RUN_PASSES)
        for name, order in (("one_rerun", keys[:3]), ("two_reruns", keys[:4]), ("with_llada15", [*keys[:3], keys[4]])):
            index, used = settle(order)
            add(name, row, order[index], used * RUN_PASSES)
        for kind in outcomes:
            if not row["dispute"]:
                for part in ("alone", "full"):
                    add(f"{kind}_{part}", row, keys[0], 2 * RUN_PASSES)
                continue
            chosen = {}
            for name, draft in row["drafts"].items():
                filler = PEER[name] if kind == "peer" else name
                chosen[name] = fills[row["doc_id"], name, filler] if draft["usable"] else empty
            result = convert(row, chosen)
            for part in ("alone", "full"):
                add(f"{kind}_{part}", row, result[part], result[f"{part}_passes"])
            label = {0: "neither", 2: "both"}.get(len(result["won"])) or f"only {result['won'][0]}'s draft"
            tally = outcomes[kind].setdefault(label, {"questions": 0, "llada_right": 0, "dream_right": 0})
            tally["questions"] += 1
            tally["llada_right"] += keys[0] is not None and keys[0] == row["gold"]
            tally["dream_right"] += keys[1] is not None and keys[1] == row["gold"]

    def compare(new, old):
        fixes = sum(a[0] and not b[0] for a, b in zip(picks[new], picks[old]))
        breaks = sum(b[0] and not a[0] for a, b in zip(picks[new], picks[old]))
        return {"fixes": fixes, "breaks": breaks, "p": mcnemar(fixes, breaks)}

    out = {"questions": len(rows), "disputes": sum(r["dispute"] for r in rows),
           "methods": {n: {"correct": sum(x[0] for x in v), "passes": round(sum(x[1] for x in v) / len(v), 1)}
                       for n, v in picks.items()},
           "outcomes": outcomes,
           "tests": {f"{a} vs {b}": compare(a, b) for a, b in (
               ("peer_full", "llada"), ("peer_full", "two_reruns"), ("peer_full", "with_llada15"), ("peer_full", "self_full"),
               ("peer_alone", "llada"), ("peer_alone", "one_rerun"), ("peer_alone", "self_alone"))}}

    def better(name):
        return out["tests"][name]["p"] < 0.05 and out["tests"][name]["fixes"] > out["tests"][name]["breaks"]

    # Passes may exceed the rerun baseline by at most 10%, else the compute differs.
    cost = {n: m["passes"] for n, m in out["methods"].items()}
    out["pass_beats_reruns"] = better("peer_full vs two_reruns") and cost["peer_full"] <= 1.1 * cost["two_reruns"]
    out["pass_peer_needed"] = better("peer_full vs self_full")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("prepare")
    first.add_argument("out", type=Path)
    first.add_argument("--limit", type=int)
    commands.add_parser("report").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        rows = prepare(args.limit)
        args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{len(rows)} questions, {sum(r['dispute'] for r in rows)} disputes")
        return
    rows = [json.loads(line) for line in (args.folder / "candidates.jsonl").open()]
    result = report(rows, load_fills(args.folder))
    (args.folder / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
