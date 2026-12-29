"""Run python counterfactual/audit.py from the worktree to audit saved common states."""
from collections import Counter
import json
from pathlib import Path

root = Path(__file__).resolve().parents[3] / "tse-ensemble-building-through-experiements/.logs/tse-study/gsm8k-block16/gsm8k"
out = Path(__file__).resolve().parents[1] / "results"


def read(arm, job):
    folder = root / arm / f"run-{job}"
    assert (folder / "exit_status").read_text().strip() == "0"
    rows = {}
    samples, = folder.glob("*/samples*.jsonl")
    with samples.open() as f:
        for s in map(json.loads, f):
            if s["filter"] == "flexible-extract":
                h = s["doc_hash"]
                assert h not in rows
                rows[h] = [s["prompt_hash"], int(s["exact_match"])]
    with (folder / "trajectories.jsonl").open() as f:
        for r in map(json.loads, f):
            row = rows[r["doc_hash"]]
            assert row[0] == r["prompt_hash"] and len(row) == 2
            state = {}
            frames = []
            for step in r["trace"]:
                act = dict(zip(step["committed_positions"], step["committed_token_ids"]))
                assert len(act) == 4 and not state.keys() & act.keys()
                frames.append((bytes().join(v.to_bytes(4, "little") for j,v in sorted(state.items())) + bytes(sorted(state)), act))
                state.update(act)
            assert len(frames) == 64 and set(state) == set(range(256))
            row.extend((frames, state))
    assert len(rows) == 1319 and all(len(r) == 4 for r in rows.values())
    return rows


def main():
    # Compare exact pre-action states, including after reconvergence.
    a, b = read("a", 490524), read("b", 490525)
    assert a.keys() == b.keys()
    counts = Counter()
    # State-specific position and value signals available without rerunning logits.
    with (out / "shared.jsonl").open("w") as f:
        for h, (p, grade, frames, final) in b.items():
            pa, ga, fa, _ = a[h]
            assert p == pa
            first = None
            for i, ((sa, x), (sb, y)) in enumerate(zip(fa, frames)):
                if sa != sb:
                    continue
                counts["shared_steps"] += 1
                if x == y:
                    continue
                common = x.keys() & y.keys()
                diff = [j for j in common if x[j] != y[j]]
                extra = x.keys() - common
                kind = ("both" if extra else "value") if diff else "order"
                counts[kind] += 1
                if first is None:
                    first = kind
                    counts["first_" + kind] += 1
                    counts["A_fixes_" + kind] += int(ga > grade)
                    counts["A_breaks_" + kind] += int(ga < grade)
                content = [j for j in extra if x[j] not in {126081, 126348}]
                same = sum(x[j] == final[j] for j in content)
                counts["A_earlier_content"] += len(content)
                counts["B_later_same"] += same
                end = i // 4 * 4 + 3
                equal = fa[end][0] == frames[end][0] and fa[end][1] == frames[end][1]
                if end < 63:
                    equal = fa[end+1][0] == frames[end+1][0]
                else:
                    equal = a[h][3] == final
                counts["rejoin_" + kind] += int(equal)
                print(json.dumps(dict(doc=h, step=i, kind=kind, a=x, b=y,
                                      rejoin=equal, earlier=len(content), later_same=same)), file=f)
    print(json.dumps(counts, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
