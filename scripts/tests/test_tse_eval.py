"""Run with python -m pytest /home/sarthak.malla/dllm-epiplexity/scripts/tests/test_tse_eval.py."""

import json
import pickle
import struct
import sys
import zlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from lm_eval.api.instance import Instance
from lm_eval import evaluator

from dllm.pipelines.tse import eval as tse_eval
from dllm.pipelines.tse.ctca.distribution_trace import DistributionTrace
from dllm.pipelines.tse.models import TSEConfig


class FakeTokenizer:
    eos_token_id = 10
    eot_token_id = 11
    eos_token = "</s>"
    eot_token = "<|eot_id|>"

    def __init__(self, role):
        self.role = role
        self.inputs = []

    def apply_chat_template(self, messages, **kwargs):
        content = messages[0]["content"]
        if self.role == "master":
            content = content.strip()
        return f"{self.role}: {content}"

    def __call__(self, text, *, add_special_tokens, **kwargs):
        self.inputs.append((text, add_special_tokens))
        return {"input_ids": torch.tensor([[7]])}

    def batch_decode(self, rows, **kwargs):
        pieces = {
            1: "first",
            2: "second",
            3: " STOP tail",
            4: " tail",
            5: "<|eo",
            6: "t_id|>",
        }
        return ["".join(pieces[token] for token in row) for row in rows]


def make_harness():
    harness = tse_eval.TSEEvalHarness.__new__(tse_eval.TSEEvalHarness)
    harness.config = TSEConfig("test/master", "test/auxiliary", max_new_tokens=4)
    harness.batch_size = 2
    harness.selection_mode = "tse"
    harness.baseline_model = "b"
    harness.tokenizer = FakeTokenizer("master")
    harness.auxiliary_tokenizer = FakeTokenizer("auxiliary")
    harness._progress_wandb_run = None
    harness._ctca_trace_path = None
    harness._distribution_trace = None
    return harness


def test_chat_request_keeps_auxiliary_prompt_when_master_text_collides():
    renderer = make_harness()
    contexts = [
        renderer.apply_chat_template([{"role": "user", "content": content}])
        for content in ("question", "question ")
    ]
    assert contexts[0] == contexts[1]
    requests = [
        Instance("generate_until", {}, (context, {}), index)
        for index, context in enumerate(contexts)
    ]
    harness = make_harness()
    forwards = []

    def sample(prompts, **kwargs):
        forwards.append(kwargs["auxiliary_inputs"])
        answer_token = len(forwards)
        return torch.tensor([[7, answer_token, 10, 4, 4]] * len(prompts))

    harness.sampler = SimpleNamespace(sample=sample)
    requests = pickle.loads(pickle.dumps(requests))
    assert harness.generate_until(requests) == ["first", "first"]
    assert harness.generate_until(requests) == ["second", "second"]
    assert harness.tokenizer.inputs == [("master: question", False)] * 4
    assert harness.auxiliary_tokenizer.inputs == [
        ("auxiliary: question", False),
        ("auxiliary: question ", False),
    ] * 2


def test_plain_text_is_tokenized_by_both_models():
    harness = make_harness()
    harness._encode_prompts(("plain text",))

    assert harness.tokenizer.inputs == [("plain text", True)]
    assert harness.auxiliary_tokenizer.inputs == [("plain text", True)]


def test_union_output_uses_exact_strings_and_existing_stop_sequences():
    harness = make_harness()
    harness.config.ctca_commitment_mode = "union"
    harness.config.max_new_tokens = 1
    harness.sampler = SimpleNamespace(sample=lambda *args, **kwargs: [" counter is STOP tail"])
    requests = [Instance("generate_until", {}, ("question", {"until": [" STOP"]}), 0)]

    assert harness.generate_until(requests) == [" counter is"]


def test_ctca_eval_writes_trace_only_for_the_requested_document(tmp_path):
    harness = make_harness()
    harness._ctca_trace_path = tmp_path / "trace.jsonl"
    harness._ctca_trace_doc_id = 23
    harness.tokenizer.mask_token_id = 12

    def sample(prompts, **kwargs):
        if len(prompts) == 2:
            assert kwargs["trace_sample_index"] == 1
            kwargs["trace_callback"]("commit", {"commits": []})
        else:
            assert "trace_callback" not in kwargs
        return torch.tensor([[7, 1, 10, 4, 4]] * len(prompts))

    harness.sampler = SimpleNamespace(sample=sample)
    requests = [
        Instance("generate_until", {}, ("question", {}), 0, ("gsm8k_cot", doc_id, 1))
        for doc_id in (22, 23, 24)
    ]

    assert harness.generate_until(requests) == ["first"] * 3
    records = [json.loads(line) for line in harness._ctca_trace_path.read_text().splitlines()]
    assert [record["event"] for record in records] == ["start", "commit", "final"]
    assert all(record["doc_id"] == 23 for record in records)
    assert records[-1]["response"] == "first"


def test_full_trace_exports_original_doc_id_and_complete_probability_rows(tmp_path):
    cases = [{"doc_id": 11}, {"doc_id": 27}]
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps({"gsm8k_cot": [11, 27], "cases": cases}))
    tokenizer = SimpleNamespace(get_vocab=lambda: {"a": 0, "b": 1})
    writer = DistributionTrace(tmp_path, manifest, tokenizer, tokenizer)
    writer.write(1, "start", {})
    writer.write(1, "commit", {
        "distribution_positions": [6, 9],
        "distributions": (
            torch.tensor([[1., 0.], [.25, .75]]),
            torch.tensor([[.5, .5, 0.], [.125, .25, .625]]),
            torch.tensor([[.75, .25], [0., 1.]]),
        ),
    })
    writer.write(1, "final", {"response": "<example>"})

    directory = tmp_path / "doc-27"
    position = json.loads((directory / "trace.jsonl").read_text().splitlines()[1])
    assert position["doc_id"] == 27
    assert position["distribution_widths"] == [2, 3, 2]
    row = position["distribution_rows"][1]
    raw = (directory / "probabilities.bin").read_bytes()[row["start"]:row["start"] + row["bytes"]]
    assert struct.unpack("<7f", zlib.decompress(raw)) == (.25, .75, .125, .25, .625, 0., 1.)
    assert "\\u003cexample>" in (directory / "trace.html").read_text()


@pytest.mark.parametrize(
    ("generated", "eot_token_id", "until"),
    [
        ([1, 10, 4, 4], 11, None),
        ([1, 11, 4, 4], 11, []),
        ([1, 5, 6, 4], None, ["Q:"]),
        ([1, 5, 6, 4], None, ["id|>"]),
        ([1, 3, 10, 4], 11, " STOP"),
    ],
)
def test_decode_trims_only_generation_at_native_and_task_stops(
    generated, eot_token_id, until
):
    harness = make_harness()
    harness.tokenizer.eot_token_id = eot_token_id
    request_kwargs = {"until": until}
    original_kwargs = deepcopy(request_kwargs)

    # The prompt itself contains EOS and must stay outside stop detection.
    answer = harness._decode_outputs(
        torch.tensor([[10, 7, *generated]]),
        [torch.tensor([10, 7])],
        (request_kwargs,),
    )

    assert answer == ["first"]
    assert request_kwargs == original_kwargs


def test_cli_ignores_lm_eval_request_and_response_caches(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(tse_eval, "cli_evaluate", calls.append)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval.py", "--model", "tse_llada", "--tasks", "gsm8k_cot",
            "--cache_requests", "true", "--use_cache", str(tmp_path / "cache"),
        ],
    )

    tse_eval.main()

    assert len(calls) == 1
    assert calls[0].use_cache is None
    assert calls[0].cache_requests is None
    assert calls[0].tasks == "gsm8k_cot"


@pytest.mark.parametrize("samples", [None, {"gsm8k_cot": [0, 27]}])
def test_cli_registers_flexible_gsm8k_for_full_and_selected_runs(
    monkeypatch, tmp_path, samples
):
    config_dir = Path(__file__).resolve().parents[2] / "scripts" / "tse" / "configs"
    args = [
        "eval.py", "--model", "tse_llada", "--tasks", "gsm8k_cot",
        "--include_path", str(config_dir), "--log_samples",
        "--output_path", str(tmp_path / "results.json"),
    ]
    if samples is not None:
        args.extend(("--samples", json.dumps(samples)))
    calls = []
    monkeypatch.setattr(evaluator, "simple_evaluate", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(sys, "argv", args)

    tse_eval.main()

    assert len(calls) == 1
    call = calls[0]
    assert call["tasks"] == ["gsm8k_cot"]
    assert call["limit"] is None
    assert call["samples"] == samples
    config = call["task_manager"]._get_config("gsm8k_cot")
    assert config["test_split"] == "test"
    assert [entry["name"] for entry in config["filter_list"]] == ["flexible-extract"]


def test_harness_rejects_programmatic_response_cache():
    with pytest.raises(ValueError, match="requires fresh decoding"):
        make_harness().set_cache_hook(SimpleNamespace(dbdict={}))
