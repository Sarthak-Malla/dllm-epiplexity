"""Referee rule on saved 128-step, zero-example GSM8K training answers (CPU).

Run: python /home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/fresh_128.py
Uses each run's own saved correctness; answers are compared by their final number.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/juan.guevara/naruto/dllm-linear-probe/scripts/referee")
from referee import mcnemar, settle

ROOT = "/home/juan.guevara/naruto/dllm-epiplexity/.logs/"
RUNS = {
    "431372": "mdlm-gsm8k-llada-dream-commit-actions/replication/fused_position_replication/431372",
    "430959": "mdlm-gsm8k-llada-dream-commit-actions/support/commit_support/430959",
    "432695": "ctca-gsm8k-llada-dream-periodic-js-ensemble-pilot-20261124/432695",
    "432899": "ctca-gsm8k-llada-dream-selective-js-ensemble-pilot-20261124/432899",
}


def last_number(text):
    found = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.split("Answer:")[-1]) or re.findall(
        r"-?\d[\d,]*(?:\.\d+)?", text
    )
    return float(found[-1].replace(",", "")) if found else None


for job, path in RUNS.items():
    rows = [json.loads(line)["branches"] for line in open(f"{ROOT}{path}/trajectory.jsonl")]
    arms = [a for a in rows[0] if a != "dream_multi"]
    score = {a: sum(r[a]["correct"] for r in rows) for a in rows[0]}
    print(f"\n{job}: {len(rows)} questions, correct alone {score}")
    pairs = [(r[a], r[b]) for r in rows for a in arms for b in arms if a < b]
    same = [(x, y) for x, y in pairs if last_number(x["response"]) == last_number(y["response"]) is not None]
    print("  same number but different saved correctness:", sum(x["correct"] != y["correct"] for x, y in same), "of", len(same))
    agree = [r for r in rows if last_number(r["llada"]["response"]) == last_number(r["dream"]["response"]) is not None]
    print(f"  models agree on {len(agree)}, right on {sum(r['llada']['correct'] for r in agree)}")
    for third in arms:
        if third in ("llada", "dream"):
            continue
        for base, other in (("llada", "dream"), ("dream", "llada")):
            order = (base, other, third)
            pick = [r[order[settle([last_number(r[a]["response"]) for a in order])[0]]]["correct"] for r in rows]
            fixes = sum(p and not r[base]["correct"] for p, r in zip(pick, rows))
            breaks = sum(r[base]["correct"] and not p for p, r in zip(pick, rows))
            print(f"  base {base:5} referee {third:15} {sum(pick)} = {100 * sum(pick) / len(rows):.1f}%  fixes {fixes} breaks {breaks} p={mcnemar(fixes, breaks):.4f}")

print("\n431372 rescored by final number against the gold answer")
folder = ROOT + RUNS["431372"]
gold = {}
for line in open(next(Path(folder).rglob("samples_*.jsonl"))):
    row = json.loads(line)
    gold[row["doc_id"]] = float(row["doc"]["answer"].split("####")[-1].strip().replace(",", ""))
rows = [json.loads(line) for line in open(folder + "/trajectory.jsonl")]
data = [({a: last_number(b["response"]) for a, b in r["branches"].items()}, gold[r["doc_id"]], r) for r in rows]
for a in ("llada", "dream", "positions", "dream_multi"):
    print(f"  {a} alone {sum(k[a] == g for k, g, _ in data)}")
for base, other in (("llada", "dream"), ("dream", "llada")):
    order = (base, other, "positions")
    fixes = breaks = total = passes = 0
    for k, g, r in data:
        i, used = settle([k[a] for a in order])
        ok = k[order[i]] == g
        total += ok
        fixes += ok and k[base] != g
        breaks += k[base] == g and not ok
        passes += 256 + (128 + r["fusion_diagnostics"]["positions"]["peer_forwards"] if used > 2 else 0)
    print(f"  base {base} {total}/{len(data)} = {100 * total / len(data):.1f}% fixes {fixes} breaks {breaks} p={mcnemar(fixes, breaks):.1e} mean passes {passes / len(data):.0f}")
