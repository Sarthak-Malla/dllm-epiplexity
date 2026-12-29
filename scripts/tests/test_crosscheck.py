"""CPU checks for the cross-check scorer. Run: pytest scripts/tests/test_crosscheck.py -v"""

import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscheck"))
import analyze  # noqa: E402
import candidates  # noqa: E402
import score  # noqa: E402

LLADA = "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n{}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{}"
DREAM = "<|im_start|>system\nHi<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{}"


@pytest.mark.parametrize("length", [1, 3, 4, 31, 32, 200])
def test_masks_hide_each_position_once(length):
    groups = score.mask_groups(length, 8, 4, "x")
    assert sorted(sum(groups, [])) == list(range(length))
    assert len(groups) <= 8 and all(groups)
    assert groups == score.mask_groups(length, 8, 4, "x")


@pytest.mark.parametrize("template", [LLADA, DREAM])
def test_null_prompt_removes_the_problem(template):
    assert candidates.null_prompt(template.format("Q SECRET", "")) == template.format("", "")
    prefill = "Here:\n```python\ndef SECRET():"
    assert candidates.null_prompt(template.format("Q", prefill)) == template.format("", "Here:\n```python\n")


def test_normalize_keeps_indentation():
    assert candidates.normalize("\n\n    return 1\n```\n") == "    return 1\n```"


def make_row(prompt="P\n", null="N\n"):
    return {"task": "t", "doc_id": 0, "prompts": {"llada": prompt}, "null_prompts": {"llada": null},
            "answers": {"llada": {"text": "abcdefghijkl", "correct": 1},
                        "dream": {"text": "xy", "correct": 0},
                        "fused_l": {"text": "abcdefghijkl", "correct": 1},
                        "fused_d": {"text": "", "correct": 0}}}


@pytest.mark.parametrize("prompt", ["P\n", "P"])
def test_scores_return_to_their_positions(prompt):
    encode = lambda text: [ord(c) for c in text]
    args = SimpleNamespace(groups=8, span=4, max_tokens=40)
    seen = []

    def forward(batch):
        for ids, positions, targets in batch:
            assert all(ids[p] == 1 for p in positions) and ids.count(1) == len(positions)
            seen.append(ids)
        return [[-float(t) for t in targets] for _, _, targets in batch]

    records = score.score_rows([make_row(prompt)], "llada", encode, 2, 1, forward, args)
    assert [r["sources"] for r in records] == [["llada", "fused_l"], ["dream"], ["fused_d"]]
    lead = "" if prompt.endswith("\n") else "\n"
    for condition in ("full", "null"):
        assert records[0][condition] == [-float(ord(c)) for c in lead + "abcdefghijkl"]
        assert records[0][f"{condition}_end"] == -2.0
        assert records[2][condition] == []


def test_batches_cover_all_rows_within_budget():
    items = [(0, (0, "full", [0] * n)) for n in (5, 30, 7, 90, 8, 30)]
    groups = list(score.batches(items, 60))
    assert sum(map(len, groups)) == len(items)
    assert all(len(g) == 1 or len(g) * max(len(x[1][2]) for x in g) <= 60 for g in groups)


def synthetic(signal):
    rng, data = random.Random(0), {}
    for task in ("gsm8k", "mbpp"):
        docs = data[task] = {}
        for d in range(200):
            y = d % 2
            entry = {"correct": {"llada": y, "dream": 1 - y}, "length": {"llada": 5, "dream": 5}}
            for kind in ("contrast", "raw"):
                entry[kind] = {m: {s: signal * entry["correct"][s] + rng.gauss(0, 1)
                                   for s in analyze.MODELS} for m in analyze.MODELS}
            docs[d] = entry
    return data


def test_gate_opens_only_with_signal():
    strong = analyze.analyze(synthetic(1.0), draws=50)
    arms = strong["tasks"]["mbpp"]["arms"]
    assert strong["gate"]["go"]
    assert arms["contrast/both"]["auc"] > arms["contrast/llada"]["auc"] > 0.6
    # The arm is independent noise here, so its AUC should sit near chance.
    noise = analyze.analyze(synthetic(0.0), draws=50)["tasks"]["mbpp"]["arms"]
    assert abs(noise["contrast/both"]["auc"] - 0.5) < 0.12
    assert arms["length"]["auc"] == 0.5


def test_load_rejects_partial_scores(tmp_path):
    row = make_row() | {"hash": ""}
    (tmp_path / "candidates.jsonl").write_text(json.dumps(row) + "\n")
    for model in analyze.MODELS:
        (tmp_path / f"{model}.jsonl").write_text("")
    with pytest.raises(ValueError, match="incomplete"):
        analyze.load(tmp_path)


def test_auc_matches_pairwise_definition():
    rng = random.Random(1)
    pairs = [(rng.randrange(6), rng.randrange(2)) for _ in range(60)]
    pos, neg = [m for m, y in pairs if y], [m for m, y in pairs if not y]
    expected = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / len(pos) / len(neg)
    assert analyze.auc(pairs) == pytest.approx(expected)


def test_tokenizer_check_counts_changes_and_rejects_masks():
    encode = lambda text: [ord(c) for c in text]
    decode = lambda ids: "".join(map(chr, ids))
    assert score.check_tokenizer([make_row()], encode, decode, 1) == 0
    assert score.check_tokenizer([make_row()], encode, lambda ids: "?", 1) == 3
    with pytest.raises(ValueError, match="Mask token"):
        score.check_tokenizer([make_row()], encode, decode, ord("x"))


def test_gate_requires_beating_length():
    data = synthetic(1.0)
    for docs in data.values():
        for entry in docs.values():
            entry["length"] = {"llada": 5 - entry["correct"]["llada"], "dream": 5 - entry["correct"]["dream"]}
    assert not analyze.analyze(data, draws=20)["gate"]["go"]
