"""Stages 2 and 3: rewrite a draft for up to three rounds and move only on agreement (CPU).

Run from the worktree root with Math-Verify on the path:
    export PYTHONPATH=$PWD:$PWD/.cache/math_verify_0.9.0
    python scripts/rewrite/loop.py next SET RUN_DIR ROUND [--arms ...] [--limit N]
    python scripts/rewrite/loop.py report SET RUN_DIR [--arms ...] [--limit N]
    python scripts/rewrite/loop.py pool OUT.json RUN_DIR [RUN_DIR ...]
"unchecked" is the simplest alternative: take the author's first rewrite without asking anyone.
An arm is AUTHOR-PARTNER. The author writes the draft. In each round the author rewrites
one hidden half and the partner another. llada-llada and dream-dream are the one-model
controls. By default only the two arms of the decision run: the stronger model's draft
checked by the other model, and by itself. Nothing is kept between rounds except the
rewrites: next and report replay every question from its draft, so an interrupted run can
simply be started again.
"""

import argparse
import json
from collections import Counter
from functools import partial
from pathlib import Path

from rules import confirm, paired, settle
from tasks import (MODELS, PEER, SETS, clean, ct, draft_of, folders, judge, judge_job, load_set, make_job, read_fills, read_folder,
                   write_jobs)

RATIO, SEED, ROUNDS = 0.5, 20270102, 3
ARMS = ("llada-dream", "dream-llada", "llada-llada", "dream-dream")


def main_arms(name: str) -> list[str]:
    base = SETS[name]["base"]
    return [f"{base}-{PEER[base]}", f"{base}-{base}"]


def walk(row: dict, arm: str, fills: dict, rounds: int = ROUNDS) -> dict:
    """Replay one question. Returns the state after every round and the rewrites that are still missing."""
    author, partner = arm.split("-")
    now = row["drafts"][author]
    (_, right), = judge(row, [now])
    passes, seconds, used = SETS[row["set"]]["passes"][author], 0.0, set()
    out = {"right": [right], "passes": [passes], "seconds": [seconds], "decisions": [], "pending": []}
    for turn in range(1, rounds + 1):
        if out["decisions"][-1:] != ["stop"]:
            jobs = [(make_job(row, now, RATIO, f"{SEED}|{row['set']}|{row['doc_id']}|{turn}|{half}"), model)
                    for half, model in (("a", author), ("b", partner))]
            keys = [(job["doc_id"], model) for job, model in jobs]
            out["pending"] = [(job, model) for (job, model), key in zip(jobs, keys) if key not in fills]
            if out["pending"]:
                return out
            new = set(keys) - used
            passes, seconds = passes + sum(fills[k]["passes"] for k in new), seconds + sum(fills[k]["seconds"] for k in new)
            used |= new
            first, second = ({**now, "text": clean(row["set"], fills[k]["text"])} for k in keys)
            (current, right), (a, a_right), (b, _) = judge(row, [now, first, second])
            if turn == 1:  # What one rewrite by the author gives when it is always accepted.
                out["unchecked"] = {"right": a_right, "passes": out["passes"][0] + fills[keys[0]]["passes"]}
            # A short draft can leave nothing new to hide. Repeating a greedy rewrite confirms nothing.
            out["decisions"].append(confirm(current, a, b) if new and keys[0] != keys[1] else "same")
            if out["decisions"][-1] == "move":
                now, right = first, a_right
        for key, value in (("right", right), ("passes", passes), ("seconds", seconds)):
            out[key].append(value)
    return {**out, "text": now["text"]}


def load_fills(folder: Path) -> dict:
    """{(job id, model): rewrite} from every finished round."""
    fills = {}
    for model in MODELS:
        for path in folder.glob(f"round*.{model}.jsonl"):
            fills |= {(job, model): fill for job, fill in read_fills(path).items()}
    return fills


def replay(rows: list[dict], arms: list[str], folder: Path, rounds: int) -> list[dict]:
    grouped: dict = {}  # Each worker only receives the rewrites of its own question.
    for (job, model), fill in load_fills(folder).items():
        grouped.setdefault(int(job.split("-")[0]), {})[job, model] = fill
    return ct.every(partial(replay_one, arms, rounds), [(row, grouped.get(row["doc_id"], {})) for row in rows])


def replay_one(arms: list[str], rounds: int, job: tuple[dict, dict]) -> dict:
    """All arms of one question in one worker, which then runs equal programs only once."""
    return {arm: walk(job[0], arm, job[1], rounds) for arm in arms}


def plan_round(rows: list[dict], arms: list[str], folder: Path, turn: int) -> dict:
    """Write the missing rewrites of one round, one file per model. Arms share equal rewrites."""
    jobs: dict = {model: {} for model in MODELS}
    for walked in replay(rows, arms, folder, turn):
        for state in walked.values():
            for job, model in state["pending"]:
                jobs[model][job["doc_id"]] = {**job, "prompts": {model: job["prompts"][model]}}
    for model in MODELS:
        write_jobs(folder / f"round{turn}.{model}.jobs.jsonl", jobs[model])
    return {"round": turn, **{model: len(j) for model, j in jobs.items()}}


def draft_hours(folder: Path) -> float:
    return sum(float(json.loads(p.read_text())["total_evaluation_time_seconds"]) for p in folder.rglob("results_*.json")) / 3600


def votes(name: str, rows: list[dict], model: str) -> dict[int, dict]:
    """One model voting with itself over prompt variants: stop at the first repeated answer."""
    runs, out = {v: read_folder(f) for v, f in folders(name, model).items()}, {}
    if sorted(runs) != list(range(1, len(runs) + 1)):
        raise ValueError(f"{name}: {model} variants {sorted(runs)} are not consecutive")
    judged = ct.every(judge_job, [(r, [draft_of(name, run[r["hash"]]) for _, run in sorted(runs.items())]) for r in rows])
    for size in range(2, len(runs) + 1):
        picks = [settle([label for label, _ in answers[:size]]) for answers in judged]
        out[size] = {"right": [answers[i][1] for answers, (i, _) in zip(judged, picks)],
                     "passes": [used * SETS[name]["passes"][model] for _, used in picks]}
    return out


def mean(values: list) -> float:
    return round(sum(values) / len(values), 1)


def same_compute(sizes: dict[int, dict], passes: float) -> int | None:
    """The smallest vote that spends at least as many passes as the loop, else the largest one saved.

    Two runs can never outvote the first one, so a vote needs at least three.
    """
    able = [k for k in sorted(sizes) if k >= 3]
    return next((k for k in able if mean(sizes[k]["passes"]) >= passes), able[-1] if able else None)


def report(name: str, folder: Path, arms: list[str], limit: int | None) -> dict:
    rows = load_set(name, limit)
    walked = replay(rows, arms, folder, ROUNDS)
    if any(state["pending"] for w in walked for state in w.values()):
        raise ValueError("Some rewrites are missing. Submit the same job again")
    base = SETS[name]["base"]
    out: dict = {"set": name, "questions": len(rows), "base": base, "arms": {}, "unchecked": {}, "votes": {}, "tests": {}}
    picks: dict = {}
    for arm in arms:  # Arms with the same author share the draft and its first rewrite.
        author = arm.split("-")[0]
        picks[f"{author} draft"] = [w[arm]["right"][0] for w in walked]
        picks[f"{author} unchecked"] = [w[arm]["unchecked"]["right"] for w in walked]
        out["unchecked"][author] = {"correct": sum(picks[f"{author} unchecked"]),
                                    "passes": mean([w[arm]["unchecked"]["passes"] for w in walked])}
    hours = {m: draft_hours(folders(name, m)[1]) * len(rows) / SETS[name]["size"] for m in MODELS}
    for arm in arms:
        states, author = [w[arm] for w in walked], arm.split("-")[0]
        picks[arm] = [s["right"][-1] for s in states]
        out["arms"][arm] = {
            "correct_after_round": [sum(s["right"][r] for s in states) for r in range(ROUNDS + 1)],
            "passes_after_round": [mean([s["passes"][r] for s in states]) for r in range(ROUNDS + 1)],
            "decisions": [Counter(s["decisions"][r] for s in states if len(s["decisions"]) > r) for r in range(ROUNDS)],
            "gpu_hours": {"drafts": round(hours[author], 2), "rewrites": round(sum(s["seconds"][-1] for s in states) / 3600, 2)}}
        out["tests"][f"{arm} vs {author} draft"] = paired(picks[arm], picks[f"{author} draft"])
    for model in MODELS:
        sizes = votes(name, rows, model)
        out["votes"][model] = {k: {"correct": sum(v["right"]), "passes": mean(v["passes"])} for k, v in sizes.items()}
        arm = f"{model}-{PEER[model]}"
        size = same_compute(sizes, mean([w[arm]["passes"][-1] for w in walked])) if arm in arms else None
        if size:
            picks[f"{model} vote"], picks[f"{model} equal-compute vote"] = sizes[max(sizes)]["right"], sizes[size]["right"]
            out["votes"][model] |= {"decides": max(sizes), "equal_compute": size}
    pair = f"{base}-{PEER[base]}"
    for other in (f"{base}-{base}", f"{PEER[base]}-{PEER[base]}", f"{base} unchecked", f"{base} vote",
                  f"{base} equal-compute vote"):
        if pair in picks and other in picks:
            out["tests"][f"{pair} vs {other}"] = paired(picks[pair], picks[other])
    main = {"pair": pair, "draft": f"{base} draft", "unchecked": f"{base} unchecked", "one_model_loop": f"{base}-{base}",
            "vote": f"{base} vote", "equal_compute_vote": f"{base} equal-compute vote"}
    (folder / "records.json").write_text(json.dumps({"set": name, "vote_runs": out["votes"][base].get("decides"),
                                                     **{k: picks.get(v) for k, v in main.items()}}))
    with (folder / "answers.jsonl").open("w") as handle:
        for row, w in zip(rows, walked):
            states = {arm: {k: s[k] for k in ("text", "right", "decisions", "passes")} for arm, s in w.items()}
            handle.write(json.dumps({"doc_id": row["doc_id"], **states}) + "\n")
    return out


def pool(folders_in: list[Path]) -> dict:
    """The fixed rule over all sets: pooled p < .05 and ahead on at least three quarters of the sets.

    "vote" is the largest saved vote and decides. "equal_compute_vote" is only reported.
    """
    records = [json.loads((f / "records.json").read_text()) for f in folders_in]
    out: dict = {"vote_runs_by_set": {r["set"]: r["vote_runs"] for r in records}}
    for other in ("draft", "unchecked", "vote", "equal_compute_vote", "one_model_loop"):
        if any(r[other] is None or r["pair"] is None for r in records):
            out[other] = "missing on " + ", ".join(r["set"] for r in records if r[other] is None or r["pair"] is None)
            continue
        net = {r["set"]: sum(r["pair"]) - sum(r[other]) for r in records}
        test = paired([x for r in records for x in r["pair"]], [x for r in records for x in r[other]])
        out[other] = {"net_by_set": net, **test, "pair_better": test["p"] < 0.05 and test["fixes"] > test["breaks"]
                      and sum(n > 0 for n in net.values()) >= 0.75 * len(net)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("next", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("set", choices=SETS)
        sub.add_argument("folder", type=Path)
        if command == "next":
            sub.add_argument("round", type=int, choices=range(1, ROUNDS + 1))
        sub.add_argument("--arms", nargs="+", choices=ARMS, help="Default: the two arms of the decision")
        sub.add_argument("--limit", type=int, help="Keep only the first N questions")
    last = commands.add_parser("pool")
    last.add_argument("out", type=Path)
    last.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command != "pool":
        args.arms = args.arms or main_arms(args.set)
    if args.command == "next":
        print(json.dumps(plan_round(load_set(args.set, args.limit), args.arms, args.folder, args.round)))
        return
    result = pool(args.folders) if args.command == "pool" else report(args.set, args.folder, args.arms, args.limit)
    (args.out if args.command == "pool" else args.folder / "report.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
