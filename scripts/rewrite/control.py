"""Stage 1: is the second model needed to confirm a rewrite? (CPU)

Run from the worktree root with Math-Verify on the path:
    export PYTHONPATH=$PWD:$PWD/.cache/math_verify_0.9.0
    python scripts/rewrite/control.py saved SET               # reproduce the earlier table
    python scripts/rewrite/control.py prepare SET OUT_DIR [--limit N]
    python scripts/rewrite/control.py report SET OUT_DIR
    python scripts/rewrite/control.py pool ROOT_DIR           # decision over all four sets
SET is gsm8k, math500, mbpp or humaneval. Both arms start from the author's saved
rewrite. The second rewrite hides a new half of the words and is written by the author
(author arm) or by the other model (pair arm). Only the model of that rewrite differs.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from rules import check_gap, check_quality, confirm, paired, sign_flip
from tasks import MODELS, PEER, SETS, clean, conversion, ct, judge_job, load_set, make_job, read_fills, write_jobs

OLD = Path("/home/juan.guevara/naruto/dllm-linear-probe/.logs")
LEGACY = {"gsm8k": OLD / "conversion" / "537560", **{t: OLD / "conversion_tasks" / t for t in ("math500", "mbpp", "humaneval")}}
RATIO, SEED = 0.5, 20270102
MIN_WORDS = 4  # With fewer free words, two halves are almost the same.


def usable_drafts(name: str, limit: int | None = None) -> list[tuple[dict, str]]:
    """(question, author) for every draft that was rewritten before."""
    rows, found = {r["doc_id"]: r for r in load_set(name)}, []
    with (LEGACY[name] / "candidates.jsonl").open() as handle:
        for old in map(json.loads, handle):
            for author, draft in old["drafts"].items():
                if old["dispute"] and draft["usable"]:
                    if clean(name, draft["text"]) != rows[old["doc_id"]]["drafts"][author]["text"]:
                        raise ValueError(f"{name}: draft {old['doc_id']} {author} differs from its saved run")
                    found.append((rows[old["doc_id"]], author))
    keep = sorted({row["doc_id"] for row, _ in found})[:limit]
    return [(row, author) for row, author in found if row["doc_id"] in keep]


def texts_of(row: dict, author: str, rewrites: list[dict]) -> tuple[dict, list[dict]]:
    """The judge job of one draft followed by its rewrites."""
    draft = row["drafts"][author]
    return row, [draft, *({**draft, "text": clean(row["set"], r["text"])} for r in rewrites)]


def saved(name: str) -> dict:
    """When the other model's saved rewrite changes the answer, what did the author's own rewrite do?"""
    old, drafts = conversion.load_fills(LEGACY[name]), usable_drafts(name)
    jobs = [texts_of(row, a, [old[row["doc_id"], a, a], old[row["doc_id"], a, PEER[a]]]) for row, a in drafts]
    table: dict = {}
    for (draft, right), (own, _), (other, other_right) in ct.every(judge_job, jobs):
        if draft is None or other in (None, draft):
            continue
        kind = "same new answer" if own == other else "keeps the old answer" if own == draft else "goes elsewhere"
        row = table.setdefault(kind, {"changes": 0, "fixes": 0, "breaks": 0})
        row["changes"] += 1
        row["fixes"] += other_right and not right
        row["breaks"] += right and not other_right
    return {"set": name, "drafts": len(drafts), "author's own rewrite": table}


def plan_job(item: tuple[dict, str]) -> dict:
    row, author = item
    return make_job(row, row["drafts"][author], RATIO, f"{SEED}|{row['set']}|{row['doc_id']}|{author}")


def prepare(name: str, out: Path, limit: int | None) -> dict:
    drafts = usable_drafts(name, limit)
    jobs = ct.every(plan_job, drafts)
    plan = [{"doc_id": row["doc_id"], "author": author, "job": job["doc_id"], "free_words": job["drafts"]["text"]["mask"]["free_words"]}
            for (row, author), job in zip(drafts, jobs)]
    write_jobs(out / "jobs.jsonl", {job["doc_id"]: job for job in jobs})
    (out / "plan.json").write_text(json.dumps(plan))
    return {"set": name, "drafts": len(plan), "few_free_words": sum(p["free_words"] < MIN_WORDS for p in plan)}


def collect(name: str, out: Path) -> list[dict]:
    """One record per draft: what was right before and after, for both arms."""
    old, rows = conversion.load_fills(LEGACY[name]), {r["doc_id"]: r for r in load_set(name)}
    new, plan = {m: read_fills(out / f"{m}.jsonl") for m in MODELS}, json.loads((out / "plan.json").read_text())
    jobs, chosen = [], []
    for p in plan:
        rewrites = [old[p["doc_id"], p["author"], p["author"]], new[p["author"]][p["job"]], new[PEER[p["author"]]][p["job"]]]
        chosen.append(rewrites)
        jobs.append(texts_of(rows[p["doc_id"]], p["author"], rewrites))
    records = []
    for p, rewrites, judged in zip(plan, chosen, ct.every(judge_job, jobs)):
        (draft, right), (first, first_right), (own, _), (other, _) = judged
        record = {**p, "draft_right": right, "first_right": first_right, "first_changes": first is not None and first != draft}
        for arm, second, rewrite in (("author", own, rewrites[1]), ("pair", other, rewrites[2])):
            decision = confirm(draft, first, second)
            # Both arms adopt the author's first rewrite, so an accepted answer is the same text in both.
            record |= {f"{arm}_decision": decision, f"{arm}_right": first_right if decision == "move" else right,
                       f"{arm}_kept": draft is not None and second == draft, f"{arm}_passes": rewrites[0]["passes"] + rewrite["passes"],
                       f"{arm}_seconds": rewrite["seconds"]}
        records.append(record)
    return records


def gap_by_question(records: list[dict]) -> list[int]:
    gaps: Counter = Counter()
    for r in records:
        gaps[r["doc_id"]] += r["pair_right"] - r["author_right"]
    return list(gaps.values())


def summarize(records: list[dict]) -> dict:
    right = [r["draft_right"] for r in records]
    fixed = {arm: [r[f"{arm}_right"] and not r["draft_right"] for r in records] for arm in ("author", "pair")}
    out = {"drafts": len(records), "right_before": sum(right),
           # Always accepting the first rewrite. Both arms choose among exactly these changes.
           "unchecked": {"fixes": sum(r["first_changes"] and r["first_right"] and not r["draft_right"] for r in records),
                         "breaks": sum(r["first_changes"] and r["draft_right"] and not r["first_right"] for r in records)}}
    for arm in fixed:
        out[arm] = {"right_after": sum(r[f"{arm}_right"] for r in records), **paired([r[f"{arm}_right"] for r in records], right),
                    "decisions": Counter(r[f"{arm}_decision"] for r in records),
                    "rewrite_passes": round(sum(r[f"{arm}_passes"] for r in records) / len(records), 1),
                    "second_rewrite_gpu_hours": round(sum(r[f"{arm}_seconds"] for r in records) / 3600, 2)}
        if 0 < sum(right) < len(right):
            out[arm]["check_quality"] = round(check_quality(records, arm), 3)
    gaps = gap_by_question(records)
    out["pair_minus_author"] = {"net": sum(gaps), "p": sign_flip(gaps), **{k: v for k, v in paired(
        [r["pair_right"] for r in records], [r["author_right"] for r in records]).items() if k != "p"}}
    out["fixed_by"] = {"both": sum(a and b for a, b in zip(*fixed.values())),
                       "author_only": sum(a and not b for a, b in zip(*fixed.values())),
                       "pair_only": sum(b and not a for a, b in zip(*fixed.values()))}
    return out


def report(name: str, out: Path) -> dict:
    records = collect(name, out)
    (out / "records.json").write_text(json.dumps(records))
    main, few = ([r for r in records if (r["free_words"] >= MIN_WORDS) == enough] for enough in (True, False))
    result = {"set": name, "main": summarize(main), "few_free_words": summarize(few) if few else None}
    for author in MODELS:
        result[f"{author}_drafts"] = summarize([r for r in main if r["author"] == author])
    return result


def pool(root: Path) -> dict:
    """The fixed rule: pooled p < .05 and ahead on at least three of the four sets."""
    sets = {name: [r for r in json.loads((root / name / "records.json").read_text()) if r["free_words"] >= MIN_WORDS] for name in LEGACY}
    gaps = {name: gap_by_question(records) for name, records in sets.items()}
    every, net = [g for group in gaps.values() for g in group], {name: sum(g) for name, g in gaps.items()}
    p, total = sign_flip(every), sum(every)
    winner = "no clear difference"
    if p < 0.05 and sum((n > 0) if total > 0 else (n < 0) for n in net.values()) >= 3:
        winner = "pair clearly better" if total > 0 else "author alone clearly better"
    return {"net_by_set": net, "net": total, "p": p, "result": winner, "check_gap": check_gap(sets),
            "all": summarize([{**r, "doc_id": f"{name}-{r['doc_id']}"} for name, records in sets.items() for r in records])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("saved", "prepare", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("set", choices=[n for n in SETS if n in LEGACY])
        if command != "saved":
            sub.add_argument("out", type=Path)
        if command == "prepare":
            sub.add_argument("--limit", type=int, help="Keep only the first N questions")
    commands.add_parser("pool").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "saved":
        print(json.dumps(saved(args.set)))
    elif args.command == "prepare":
        print(json.dumps(prepare(args.set, args.out, args.limit)))
    else:
        result = report(args.set, args.out) if args.command == "report" else pool(args.root)
        ((args.out if args.command == "report" else args.root) / "report.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
