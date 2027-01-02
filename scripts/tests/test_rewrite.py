"""Tests for the rewrite experiments (CPU, no model).

Run from the worktree root:
    export PYTHONPATH=$PWD:$PWD/.cache/math_verify_0.9.0
    python -m pytest scripts/tests/test_rewrite.py -q --noconftest
"""

import json
import sys
from argparse import Namespace
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rewrite"))
import control  # noqa: E402
import fill  # noqa: E402
import generate  # noqa: E402
import loop  # noqa: E402
import tasks  # noqa: E402
from mask import draw, place  # noqa: E402
from rules import check_gap, confirm, mcnemar, sign_flip  # noqa: E402

TEXT = "She has 18 eggs. So 9 * 2 = $18 in total. The answer is 18."


def letters(text):
    return [ord(c) for c in text]


def pairs(text):
    """A second stand-in tokenizer with two characters per token."""
    return [sum(ord(c) * 1000**i for i, c in enumerate(text[j : j + 2])) for j in range(0, len(text), 2)]


def number_draft(text):
    return {"text": text, "lead": "", "head": ""}


def number_row(text="The answer is 18.", gold=18.0, doc_id=3):
    draft = number_draft(text)
    return {"doc_id": doc_id, "set": "gsm8k", "hash": "h", "calls": [], "target": gold, "entry": None, "before": "",
            "prompts": {"llada": "L:", "dream": "D:"}, "drafts": {"llada": draft, "dream": draft}}


def visible(text, mask):
    return "".join(text[a:b] if not hidden else "_" * (b - a) for a, b, hidden in mask["pieces"])


# What is hidden


def test_every_answer_is_hidden_and_the_ending_is_free():
    spans = tasks.answer_spans("gsm8k", number_draft(TEXT))
    mask = draw(TEXT, spans, 0.0, "s")
    assert visible(TEXT, mask) == "She has___ eggs. So 9 * 2 =____ in total. The answer is"
    assert mask["end"] == TEXT.rindex(" 18")  # The space before the answer is free too.


def test_half_of_the_free_words_is_hidden_and_seeds_differ():
    spans = tasks.answer_spans("gsm8k", number_draft(TEXT))
    masks = [draw(TEXT, spans, 0.5, seed) for seed in "stuv"]
    for mask in masks:
        shown = visible(TEXT, mask)
        assert mask["free_words"] == 13 and len(shown.replace("_", " ").split()) == 7
    assert masks[0] == draw(TEXT, spans, 0.5, "s") and len({visible(TEXT, m) for m in masks}) == 4


def test_both_tokenizers_show_the_same_text():
    mask = draw(TEXT, tasks.answer_spans("gsm8k", number_draft(TEXT)), 0.5, "s")
    shown = []
    for encode, width in ((letters, 1), (pairs, 2)):
        tokens, hidden, tail = place(TEXT, mask, encode, 16)
        keep = [t for i, t in enumerate(tokens) if i not in hidden]
        shown.append("".join(chr(t % 1000) + (chr(t // 1000) if t >= 1000 else "") for t in keep))
        assert tail == len(tokens) and hidden[-16:] == list(range(tail, tail + 16)) and len(set(hidden)) == len(hidden)
    assert shown[0] == shown[1] == visible(TEXT, mask).replace("_", "")


def test_drafts_without_an_answer_get_a_free_ending():
    mask = draw("I do not know this", [], 0.5, "s")
    tokens, hidden, tail = place("I do not know this", mask, letters, 8)
    assert mask["end"] == 18 and tail == len(tokens) == 18 and hidden[-8:] == list(range(18, 26))
    assert place("", draw("", [], 0.5, "s"), letters, 8) == ([], list(range(8)), 0)


def test_code_hides_every_return_value():
    draft = {"text": "    if x < 0:\n        return -x\n    return x", "lead": "", "head": "def f(x):\n"}
    mask = draw(draft["text"], tasks.answer_spans("humaneval", draft), 0.0, "s")
    assert visible(draft["text"], mask) == "    if x < 0:\n        return___\n    return"


def test_real_tokenizers_show_the_same_text():
    """Uses the cached tokenizer files only."""
    transformers = pytest.importorskip("transformers")
    hub = Path.home() / ".cache/huggingface/hub"
    llada = list(hub.glob("models--GSAI-ML--LLaDA-8B-Instruct/snapshots/*/tokenizer.json"))
    dream = list(hub.glob("models--Dream-org--Dream-v0-Instruct-7B/snapshots/*/vocab.json"))
    if not llada or not dream:
        pytest.skip("No cached tokenizers")
    both = (transformers.PreTrainedTokenizerFast(tokenizer_file=str(llada[0])),
            transformers.Qwen2TokenizerFast(vocab_file=str(dream[0]), merges_file=str(dream[0].with_name("merges.txt"))))
    code = "def f(x):\n    # Größe é\n    for i in range(3):\n        x += i\n    return x * 2"
    for name, text in (("gsm8k", TEXT), ("mbpp", code)):
        mask = draw(text, tasks.answer_spans(name, number_draft(text)), 0.5, "s")
        shown = []
        for tokenizer in both:
            tokens, hidden, _ = place(text, mask, lambda t: tokenizer(t, add_special_tokens=False)["input_ids"], 16)
            shown.append(tokenizer.decode([t for i, t in enumerate(tokens) if i not in hidden], clean_up_tokenization_spaces=False))
        assert shown[0] == shown[1] == "".join(text[a:b] for a, b, hidden in mask["pieces"] if not hidden)


def test_build_matches_the_decoding_loop():
    row = {**tasks.make_job(number_row(TEXT), number_draft(TEXT), 0.5, "s"), "doc_id": "3-x"}
    row["drafts"]["text"]["lead"] = "Lead "
    item = fill.build(row, "text", "dream", letters, Namespace(answer_slots=16))
    assert item["ids"][: item["start"]] == letters("D:Lead ") and item["size"] == max(item["hidden"]) + 1
    assert len(item["ids"]) == item["start"] + item["size"] and item["size"] - item["tail"] == 16


def test_a_perfect_model_restores_every_draft():
    """Hide, place and decode with a model that knows the draft. Any shifted position would show."""
    torch = pytest.importorskip("torch")
    import refill

    texts, encode, mask_id, end = [TEXT, "So 5 and 5", "def f(x):\n    return x"], letters, 1, 2
    rows = [tasks.make_job(number_row(t), number_draft(t), 0.5, "s") for t in texts]
    items = [fill.build(row, "text", "dream", encode, Namespace(answer_slots=16)) for row in rows]
    truth = [(letters("D:" + t) + [end] * 64)[:96] for t in texts]

    def forward(ids, attention):
        logits = torch.zeros(*ids.shape, 130)
        for i, known in enumerate(truth):
            for j, token in enumerate((known + [0] * ids.shape[1])[: ids.shape[1]]):
                logits[i, j, token] = 30.0 + (token != end)
        return logits

    for item, text, out in zip(items, texts, refill.refill(items, forward, mask_id, 0, [end], 16, 2)):
        assert "".join(chr(t) for t in out["tokens"] if t != end) == text and out["passes"] > 1


# What counts as the same and as right


def test_numbers_and_choices():
    row = number_row()
    judged = tasks.judge(row, [number_draft(t) for t in ("It is 18.", "so $18", "17", "none")])
    assert judged == [(0, True), (0, True), (2, False), (None, False)]
    row = {**row, "set": "bbh", "target": "(A)"}
    texts = ("Hence. So the answer is (A).", "So the answer is (A)", "the answer is (B).", "I do not know")
    assert tasks.judge(row, [number_draft(t) for t in texts]) == [(0, True), (0, True), (2, False), (None, False)]
    draft = number_draft("(A) is true. So the answer is (A).")
    assert [draft["text"][a:b] for a, b in tasks.answer_spans("bbh", draft)] == ["(A)", "(A)"]


def test_programs_are_matched_on_inputs_and_graded_on_tests():
    row = {**number_row(), "set": "mbpp", "calls": ["f(1)"], "target": "assert f(1) == 2\nassert f(3) == 6"}
    texts = ("def f(x):\n    return 2 * x", "def f(x):\n    return x + 1", "def f(x):\n    return 0", "def f(x")
    # The second matches the first on the only input, but fails a test. Matching must not know that.
    assert tasks.judge(row, [number_draft(t) for t in texts]) == [(0, True), (0, False), (2, False), (None, False)]


def test_readme_humaneval_drafts_may_restate_the_function():
    prompt = "def f(x):\n    \"\"\"Double x.\"\"\"\n"
    doc = {"entry_point": "f", "prompt": prompt}

    def sample(raw, arg):
        return {"resps": [[raw]], "filtered_resps": [["ignored"]], "doc": doc, "arguments": {"gen_args_0": {"arg_0": arg}}}

    whole = sample("Sure.\n```python\ndef f(x):\n    return 2 * x\n```\nDone", "User<a>\n\n")
    body = sample("    return 2 * x\n```", "User<a>Here is the completed function:\n```python\n" + prompt.rstrip("\n"))
    first, second = tasks.draft_of("humaneval_readme", whole), tasks.draft_of("humaneval_readme", body)
    assert first == {"text": "def f(x):\n    return 2 * x", "lead": "", "head": ""}
    assert second == {"text": "    return 2 * x", "lead": prompt, "head": prompt}
    assert tasks.prompt_of("humaneval_readme", whole) == "User<a>\n\n```python\n"
    assert tasks.prompt_of("humaneval_readme", body) == "User<a>Here is the completed function:\n```python\n"


# Decisions


@pytest.mark.parametrize("answers, decision", [
    ((1, 1, 1), "stop"), ((1, 2, 2), "move"), ((1, 1, 2), "retry"), ((1, 2, 3), "retry"), ((1, 2, 1), "retry"),
    ((1, None, None), "retry"), ((None, None, None), "retry"), ((None, 2, 2), "move"), ((1, None, 1), "retry")])
def test_confirm(answers, decision):
    assert confirm(*answers) == decision


def test_sign_flip_is_exact():
    for gaps in ([1, 1, 1, -1, 0], [1] * 9 + [-1] * 2, [2, -1, 1, 1], [0, 0], [2, 2, 2, -2]):
        sizes = [g for g in gaps if g]
        flips = [abs(sum(s * g for s, g in zip(signs, sizes))) >= abs(sum(gaps)) for signs in product((1, -1), repeat=len(sizes))]
        assert sign_flip(gaps) == pytest.approx(sum(flips) / len(flips))
    assert sign_flip([1] * 12 + [-1] * 3) == pytest.approx(mcnemar(12, 3))


def test_check_gap_finds_the_better_checker():
    records = [{"doc_id": i, "draft_right": i % 2 == 0, "pair_kept": i % 2 == 0, "author_kept": True} for i in range(40)]
    found = check_gap({"a": records, "b": records}, draws=100)
    assert found["gap"] == found["low"] == found["high"] == 1.0 and found["ahead_on"] == 2


# Stage 1


def control_records(tmp_path, monkeypatch, own, other):
    """One draft "1" with gold 2. The author's saved rewrite says 2."""
    rows = [number_row("The answer is 1.", gold=2.0)]
    monkeypatch.setattr(control, "load_set", lambda name: rows)
    monkeypatch.setattr(control.conversion, "load_fills", lambda folder: {(3, "llada", "llada"): {"text": "The answer is 2.", "passes": 7}})
    monkeypatch.setattr(control.ct, "every", lambda function, jobs: [function(j) for j in jobs])
    (tmp_path / "plan.json").write_text(json.dumps([{"doc_id": 3, "author": "llada", "job": "3-x", "free_words": 9}]))
    for model, answer in (("llada", own), ("dream", other)):
        (tmp_path / f"{model}.jsonl").write_text(json.dumps({"doc_id": "3-x", "text": f"The answer is {answer}.", "passes": 5}) + "\n")
        (tmp_path / f"{model}.times.jsonl").write_text(json.dumps({"doc_id": "3-x", "seconds": 2.0}) + "\n")
    return control.collect("gsm8k", tmp_path)


def test_control_arms_differ_only_in_the_second_rewrite(tmp_path, monkeypatch):
    (record,) = control_records(tmp_path, monkeypatch, own=1, other=2)
    assert (record["author_decision"], record["author_right"], record["author_kept"]) == ("retry", False, True)
    assert (record["pair_decision"], record["pair_right"], record["pair_kept"]) == ("move", True, False)
    assert record["pair_passes"] == record["author_passes"] == 12
    summary = control.summarize([record])
    assert summary["pair_minus_author"]["net"] == 1 and summary["fixed_by"] == {"both": 0, "author_only": 0, "pair_only": 1}
    (record,) = control_records(tmp_path, monkeypatch, own=2, other=2)
    assert control.summarize([record])["fixed_by"]["both"] == 1


def test_pool_follows_the_fixed_rule(tmp_path):
    def write(name, net):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        records = [{"doc_id": i, "free_words": 9, "draft_right": i % 2 == 0, "first_right": True, "first_changes": True,
                    **{f"{arm}_{k}": v for arm in ("author", "pair")
                        for k, v in (("kept", i % 3 == 0), ("passes", 1), ("seconds", 1), ("decision", "move"))},
                    "pair_right": i < net or i >= 20, "author_right": i < -net or i >= 20} for i in range(30)]
        (folder / "records.json").write_text(json.dumps(records))

    for name, net in zip(control.LEGACY, (4, 4, 4, -1)):
        write(name, net)
    assert control.pool(tmp_path)["result"] == "pair clearly better"
    write("math500", -1)  # Ahead on two sets only.
    assert control.pool(tmp_path)["result"] == "no clear difference"
    for name in control.LEGACY:
        write(name, -3)
    assert control.pool(tmp_path)["result"] == "author alone clearly better"


# Stages 2 and 3


def scripted(row, arm, answers, rounds=3):
    """Play a question, answering every requested rewrite from a script of (first, second) per round."""
    fills, asked = {}, []
    for _ in range(rounds + 1):
        state = loop.walk(row, arm, fills, rounds)
        if not state["pending"]:
            return state, asked
        turn = len(state["decisions"])
        for job, model in state["pending"]:
            first, second = arm.split("-")
            value = answers[turn][[m for _, m in state["pending"]].index(model) if first != second else len(asked) % 2]
            asked.append((turn, model, job["doc_id"]))
            fills[job["doc_id"], model] = {"text": TEXT.replace("18", str(value)), "passes": 10, "seconds": 1.0}
    raise AssertionError("The loop did not finish")


@pytest.mark.parametrize("arm", ["llada-dream", "llada-llada"])
def test_walk_moves_then_stops(arm):
    state, asked = scripted(number_row(TEXT.replace("18", "5")), arm, [(18, 18), (18, 18)])
    assert state["decisions"] == ["move", "stop"] and state["right"] == [False, True, True, True]
    assert state["passes"] == [64, 84, 104, 104] and state["seconds"][-1] == 4.0 and len(asked) == 4
    assert "answer is 18" in state["text"] and state["unchecked"] == {"right": True, "passes": 74}


def test_walk_keeps_the_draft_without_agreement():
    state, asked = scripted(number_row(TEXT), "llada-dream", [(5, 18), (18, 7), (6, 7)])
    assert state["decisions"] == ["retry"] * 3 and state["right"] == [True] * 4 and state["text"] == TEXT
    assert len({job for _, _, job in asked}) == 6  # Every round hides new words.


def test_arms_share_the_first_rewrite():
    row = number_row(TEXT)
    asked = {arm: [(job["doc_id"], model) for job, model in loop.walk(row, arm, {})["pending"]] for arm in loop.ARMS}
    assert asked["llada-dream"][0] == asked["llada-llada"][0]
    assert asked["llada-dream"][1][0] == asked["llada-llada"][1][0] and asked["llada-dream"][1][1] == "dream"


def test_a_repeated_greedy_rewrite_confirms_nothing():
    row = number_row("18")  # No free word, so both halves are the same.
    job, model = loop.walk(row, "llada-llada", {})["pending"][0]
    state = loop.walk(row, "llada-llada", {(job["doc_id"], model): {"text": "5", "passes": 4, "seconds": 1.0}})
    assert state["decisions"] == ["same"] * 3 and state["right"] == [True] * 4 and state["passes"] == [64, 68, 68, 68]
    assert state["unchecked"] == {"right": False, "passes": 68}
    # The other model is a second opinion even on the same words, but only once.
    other = {(job["doc_id"], m): {"text": "5", "passes": 4, "seconds": 1.0} for m in ("llada", "dream")}
    assert loop.walk(row, "llada-dream", other, rounds=1)["decisions"] == ["move"]
    other[job["doc_id"], "dream"]["text"] = "7"
    assert loop.walk(row, "llada-dream", other)["decisions"] == ["retry", "same", "same"]


def test_plan_and_report_from_files(tmp_path, monkeypatch):
    """Two rounds of files for two questions, where the other model always confirms the right answer."""
    rows = [number_row(TEXT.replace("18", "5"), doc_id=0), number_row(TEXT, doc_id=1)]
    monkeypatch.setattr(loop, "load_set", lambda name, limit=None: rows)
    monkeypatch.setattr(loop.ct, "every", lambda function, jobs: [function(j) for j in jobs])
    monkeypatch.setattr(loop, "folders", lambda name, model: {1: tmp_path / "none", 2: tmp_path / "none"})
    monkeypatch.setattr(loop, "votes", lambda name, rows, model: {3: {"right": [False, True], "passes": [192, 128]}})
    for turn in (1, 2, 3):
        counts = loop.plan_round(rows, list(loop.ARMS), tmp_path, turn)
        assert counts == {"round": turn, **dict.fromkeys(("llada", "dream"), {1: 4, 2: 2, 3: 0}[turn])}  # Equal drafts share rewrites.
        if turn == 2:
            with pytest.raises(ValueError, match="missing"):
                loop.report("gsm8k", tmp_path, list(loop.ARMS), None)
        for model in ("llada", "dream"):
            jobs = [json.loads(line) for line in (tmp_path / f"round{turn}.{model}.jobs.jsonl").open()]
            assert all(list(j["prompts"]) == [model] for j in jobs)
            (tmp_path / f"round{turn}.{model}.jsonl").write_text("".join(
                json.dumps({"doc_id": j["doc_id"], "text": TEXT, "passes": 10}) + "\n" for j in jobs))
            (tmp_path / f"round{turn}.{model}.times.jsonl").write_text("".join(
                json.dumps({"doc_id": j["doc_id"], "seconds": 3.0}) + "\n" for j in jobs) + '{"doc_id": "ha')
    out = loop.report("gsm8k", tmp_path, list(loop.ARMS), None)
    pair = out["arms"]["llada-dream"]
    assert pair["correct_after_round"] == [1, 2, 2, 2] and pair["passes_after_round"] == [64, 84, 94, 94]
    assert pair["decisions"][0] == {"move": 1, "stop": 1} and out["unchecked"]["llada"] == {"correct": 2, "passes": 74}
    assert out["tests"]["llada-dream vs llada draft"]["fixes"] == 1 and "llada-dream vs llada vote" in out["tests"]
    pooled = loop.pool([tmp_path])
    assert pooled["draft"]["net_by_set"] == {"gsm8k": 1} and pooled["vote_runs_by_set"] == {"gsm8k": 3}


def test_the_largest_vote_decides(tmp_path, monkeypatch):
    """The equal-compute vote is smaller here, and it must not replace the four-run vote in the rule."""
    rows = [number_row(TEXT, doc_id=i) for i in range(2)]
    sizes = {3: {"right": [False, False], "passes": [150, 150]}, 4: {"right": [True, True], "passes": [170, 170]}}
    done = {"right": [False, True, True, True], "passes": [64, 84, 94, 94], "seconds": [0.0] * 4, "decisions": ["move", "stop"],
            "pending": [], "text": TEXT, "unchecked": {"right": True, "passes": 74}}
    monkeypatch.setattr(loop, "load_set", lambda name, limit=None: rows)
    monkeypatch.setattr(loop, "replay", lambda rows, arms, folder, rounds: [{a: done for a in arms} for _ in rows])
    monkeypatch.setattr(loop, "folders", lambda name, model: {1: tmp_path / "none"})
    monkeypatch.setattr(loop, "votes", lambda name, rows, model: sizes)
    out = loop.report("gsm8k", tmp_path, loop.main_arms("gsm8k"), None)
    assert out["votes"]["llada"]["decides"] == 4 and out["votes"]["llada"]["equal_compute"] == 3
    assert out["tests"]["llada-dream vs llada vote"]["fixes"] == 0
    assert out["tests"]["llada-dream vs llada equal-compute vote"]["fixes"] == 2


def test_a_run_is_done_only_when_every_question_is_there(tmp_path):
    for shard in (1, 2):
        (tmp_path / f"shard{shard}of2").mkdir()
        (tmp_path / f"shard{shard}of2" / "samples_x.jsonl").write_text(json.dumps({"doc_hash": str(shard), "doc_id": shard}) + "\n")
        assert generate.finish(tmp_path, 2) == (shard == 2) == (tmp_path / "done").exists()


def test_readme_settings_match_the_example_scripts(tmp_path):
    """Model options and number of examples must equal those of examples/{llada,dream}/eval.sh."""
    for model in tasks.MODELS:
        script = (tasks.ROOT / "examples" / model / "eval.sh").read_text()
        for name in ("humaneval_readme", "mbpp_readme", "mbpp_fresh"):
            _, options = generate.command_of(name, model, "t", tmp_path)
            (call,) = [c for c in script.split("accelerate launch") if f"--tasks {name.split('_')[0]}_instruct_{model} " in c]
            value = {k: options[options.index(k) + 1] for k in ("--num_fewshot", "--model_args")}
            assert f"--num_fewshot {value['--num_fewshot']} " in call
            assert value["--model_args"].split(",", 1)[1] == call.split("${model_name_or_path},")[1].split('"')[0]


def test_variants_change_only_the_prompt():
    """Variant 1 must be the README prompt, and the four prompts must differ."""
    utils = pytest.importorskip("lm_eval.utils")
    for name in ("humaneval_readme", "mbpp_readme", "bbh"):
        for model in tasks.MODELS:
            configs = [generate.config_of(name, model, v) for v in (1, 2, 3, 4)]
            assert len({c["doc_to_text"] for c in configs}) == 4 and len({c["include"] for c in configs}) == 1
            if name != "bbh":
                assert configs[0]["doc_to_text"] == utils.load_yaml_config(configs[0]["include"], mode="simple")["doc_to_text"]
                assert all(c.keys() == {"task", "include", "doc_to_text"} for c in configs)


def test_same_compute_never_favours_the_loop():
    sizes = {2: {"passes": [128]}, 3: {"passes": [150]}, 4: {"passes": [170]}}
    assert [loop.same_compute(sizes, p) for p in (100, 140, 160, 999)] == [3, 3, 4, 4]
    assert loop.same_compute({2: {"passes": [128]}}, 1) is None


def test_loop_pool_needs_most_sets(tmp_path):
    def write(name, wins):
        (tmp_path / name).mkdir(exist_ok=True)
        other = [False] * wins + [True] * 10
        (tmp_path / name / "records.json").write_text(json.dumps(
            {"set": name, "vote_runs": 4, "pair": [True] * (wins + 10), "one_model_loop": None,
                 **dict.fromkeys(("draft", "unchecked", "vote", "equal_compute_vote"), other)}))
        return tmp_path / name

    out = loop.pool([write(n, w) for n, w in (("a", 5), ("b", 5), ("c", 5), ("d", 0))])
    assert out["draft"]["pair_better"] and out["one_model_loop"].startswith("missing")
    assert not loop.pool([write(n, w) for n, w in (("a", 9), ("b", 9), ("c", 0), ("d", 0))])["vote"]["pair_better"]
