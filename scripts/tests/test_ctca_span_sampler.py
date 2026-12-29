"""Run python -m pytest scripts/tests/test_ctca_span_sampler.py for Stage 05."""

import json
import math
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from lm_eval.api.instance import Instance

from dllm.pipelines.tse import eval as tse_eval
from dllm.pipelines.tse import loader
from dllm.pipelines.tse.ctca.native import SpanSearchConfig
from dllm.pipelines.tse.ctca_sampler import CTCATSESampler
from dllm.pipelines.tse.models import TSEConfig
from dllm.pipelines.tse.sampler import TSESampler
from scripts.tse import smoke
from test_ctca import ToyTokenizer


class TraceTokenizer(ToyTokenizer):
    def __init__(self, pieces):
        super().__init__([*pieces, "#", "_"], mask_token="#", pad_token="_")
        self.eos_token = "_"

    def __call__(self, text, *, return_tensors=None, **kwargs):
        encoded = super().__call__(text, **kwargs)
        if return_tensors == "pt":
            encoded["input_ids"] = torch.tensor([encoded["input_ids"]])
        return encoded

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row, **kwargs) for row in rows]


class NativeModel(torch.nn.Module):
    """Return known distributions at each unresolved mask in each forward round."""

    def __init__(self, tokenizer, rounds, *, dream=False):
        super().__init__()
        self.tokenizer = tokenizer
        self.rounds = rounds
        self.config = SimpleNamespace(
            vocab_size=len(tokenizer.get_vocab()), model_type="Dream" if dream else "llada",
        )
        self.calls = []

    def forward(self, ids, attention_mask):
        round_index = len(self.calls)
        self.calls.append((ids.tolist(), attention_mask.tolist()))
        predictions = self.rounds[min(round_index, len(self.rounds) - 1)]
        logits = torch.full((*ids.shape, self.config.vocab_size), -80., device=ids.device)
        for sample, row in enumerate(ids):
            positions = ((row == self.tokenizer.mask_token_id) & attention_mask[sample].bool()).nonzero()
            for index, position in enumerate(positions.flatten().tolist()):
                text, probability = predictions[min(index, len(predictions) - 1)]
                column = position - (self.config.model_type == "Dream")
                token = self.tokenizer.get_vocab()[text]
                alternative = self.tokenizer.get_vocab()[" ?"]
                logits[sample, column, token] = math.log(probability)
                logits[sample, column, alternative] = math.log1p(-probability)
        return SimpleNamespace(logits=logits)


def build_pair(mode, master="a", *, alpha=.5):
    a = TraceTokenizer(["Q", " am", " playing", " outside", " play", "ing", " ?"])
    b = TraceTokenizer(["Q", " am", " play", "ing", " outside", " ?"])
    rounds_a = [[(" am", .90), (" playing", .98), (" outside", .60)],
                [(" am", .99), (" outside", .75)], [(" outside", .95)]]
    rounds_b = [[(" am", .95), (" play", .97), ("ing", .98)],
                [(" am", .94), (" outside", .82)], [(" outside", .92)]]
    if master == "b":
        rounds_b = [[(" am", .95), (" play", .99), ("ing", .78)],
                    [(" am", .99), ("ing", .84)], [("ing", .95)]]
        rounds_a = [[(" am", .94), (" playing", .82), (" outside", .55)],
                    [(" am", .96), ("ing", .87)], [("ing", .92)]]
    models = loader.TSEModels(NativeModel(a, rounds_a), NativeModel(b, rounds_b, dream=True), a, b)
    config = TSEConfig(
        "test/a", "test/b", model_a_device="cpu", model_b_device="cpu", fusion_device="cpu",
        master_model=master, ctca_enabled=True, ctca_alignment=mode, alpha=alpha,
        ctca_span_search=SpanSearchConfig(max_length=2),
    )
    return loader.build_tse_sampler(config, models), models, config


def generate(sampler, config, **kwargs):
    events = []
    options = dict(max_new_tokens=3, steps=3, block_size=3, alpha=config.alpha)
    options.update(kwargs)
    output = sampler.sample(
        [[0]], auxiliary_inputs=[[0]], trace_callback=lambda event, payload: events.append((event, payload)),
        **options,
    )
    return output, [payload for event, payload in events if event == "span_commit"]


@pytest.mark.parametrize("mode", ["c1", "c2", "c3", "c4"])
@pytest.mark.parametrize("master", ["a", "b"])
def test_three_step_ctca_trace(mode, master):
    sampler, models, config = build_pair(mode, master, alpha=.7)
    output, trace = generate(sampler, config)
    assert [item["scheduled"] for item in trace] == [1, 1, 1]
    assert [item["active_positions"] for item in trace] == [[0, 1, 2], [0, 2], [2]]
    assert [item["commits"][0]["position"] for item in trace] == [1, 0, 2]
    assert sampler.master_tokenizer.decode(output[0, 1:].tolist()) == (
        " am playing outside" if master == "a" else " am playing"
    )
    for role in ("a", "b"):
        model = models.model_for(role)
        assert len(model.calls) == 3
        assert [batch[0].count(model.tokenizer.mask_token_id) for batch, _ in model.calls] == [3,2,1]
    auxiliary = sampler.auxiliary_model
    if master == "a":
        ids = auxiliary.calls[1][0][0]
        assert ids[2:4] == [models.tokenizer_b.get_vocab()[text] for text in (" play", "ing")]

    found = [match for r in trace[0]["regions"] for match in r["matches"] if " playing" in match["texts"]]
    if mode == "c1":
        assert found == []
    else:
        match, = found
        assert match["start"] == (1, 1)
        assert match["end"] == ((2, 3) if master == "a" else (3, 2))
        expected = .3 if master == "a" else .7
        if mode == "c4":
            expected *= min(match["master_coverage"], match["auxiliary_coverage"])
        assert match["auxiliary_weight"] == pytest.approx(expected)


def test_schedule_blocks_padding_and_focused_trace(monkeypatch):
    sampler, models, config = build_pair("c4")
    with monkeypatch.context() as patch:
        patch.setattr(
            "dllm.pipelines.tse.ctca_sampler.get_num_transfer_tokens",
            lambda eligible, *args, **kwargs: eligible.new_tensor([[2, 2, 1]], dtype=torch.long),
        )
        output, trace = generate(
            sampler, config, max_new_tokens=5, steps=3, block_size=5, trace_sample_index=0
        )
    assert [t["scheduled"] for t in trace] == [2, 2, 1]
    assert [len(t["commits"]) for t in trace] == [2, 2, 1]
    assert sampler.master_tokenizer.mask_token_id not in output[0, 1:].tolist()
    events = []
    sampler, models, config = build_pair("c4")
    output = sampler.sample(
        [[0], [0, 1]], auxiliary_inputs=[[0, 1], [0]], max_new_tokens=4, steps=4, block_size=2,
        trace_callback=lambda event, payload: events.append(payload) if event == "span_commit" else None,
        trace_sample_index=1,
    )
    assert all(event["sample"] == 1 for event in events)
    assert events[0]["active_positions"] == [0, 1]
    assert events[2]["active_positions"] == [2, 3]
    assert events[1]["active_positions"] == list({0, 1} - {events[0]["commits"][0]["position"]})
    assert events[3]["active_positions"] == list({2, 3} - {events[2]["commits"][0]["position"]})
    assert len(models.model_a.calls) == len(models.model_b.calls) == 4
    assert output[0, -1].item() == sampler.master_tokenizer.pad_token_id
    assert output[1, :2].tolist() == [0, 1]


def test_zero_weight_matches_standalone_and_invalid_auxiliary_abstains(monkeypatch):
    sampler, models, config = build_pair("c4", alpha=1)
    baseline, baseline_models, _ = build_pair("c4")
    standalone = TSESampler(baseline_models.model_a, None, baseline.master_tokenizer, "cpu")
    expected = standalone.sample([[0]], max_new_tokens=3, steps=3, block_size=3)
    output, _ = generate(sampler, config)
    assert torch.equal(output, expected)

    sampler, models, config = build_pair("c4")
    native_forward = models.model_b.forward

    def invalid(ids, attention_mask):
        output = native_forward(ids, attention_mask)
        output.logits.fill_(torch.nan)
        return output

    monkeypatch.setattr(models.model_b, "forward", invalid)
    output, trace = generate(sampler, config)
    assert torch.equal(output, expected)
    for step in trace:
        assert step["active_positions"] == step["invalid_auxiliary_positions"]
        assert all(not region["matches"] for region in step["regions"])


@pytest.mark.parametrize("kwargs", [
    {"ctca_enabled": False}, {"ctca_commitment_mode": "union"}, {"capture_logits": True},
    {"weighting_mode": "online_entropy"}, {"stochastic_transfer": True}, {"ctca_alignment": "other"},
])
def test_invalid_configs(kwargs):
    _, models, config = build_pair("c4")
    with pytest.raises(ValueError, match="CTCA"):
        loader.build_tse_sampler(replace(config, **kwargs), models)


@pytest.mark.parametrize("kwargs", [
    {"selection_mode": "baseline"}, {"temperature": .5}, {"trace_distributions": True, "trace_sample_index": 0},
    {"capture_logits": True}, {"remasking": "random"},
])
def test_direct_sampler_rejects_incompatible_options(kwargs):
    sampler, models, config = build_pair("c4")
    with pytest.raises(ValueError, match="SA-CTCA"):
        generate(sampler, config, **kwargs)
    assert models.model_a.calls == models.model_b.calls == []


def test_eval_uses_opt_in_sampler_and_writes_json_trace(monkeypatch, tmp_path):
    _, models, _ = build_pair("c4")
    monkeypatch.setattr(loader, "get_model", lambda args, **kw: models.model_for(args.model_name_or_path[-1]))
    monkeypatch.setattr(loader, "get_tokenizer", lambda args: models.tokenizer_for(args.model_name_or_path[-1]))
    monkeypatch.setattr(tse_eval.accelerate, "Accelerator",
                        lambda: SimpleNamespace(process_index=0, num_processes=1))
    path = tmp_path / "trace.jsonl"
    harness = tse_eval.TSEEvalHarness(
        model_a="test/a", model_b="test/b", model_a_device="cpu", model_b_device="cpu",
        fusion_device="cpu", ctca_enabled="true", ctca_alignment="c4", ctca_span_beam="4",
        ctca_span_max_length=2, max_new_tokens=3, steps=3, block_size=3, ctca_trace_path=path,
    )
    request = Instance("generate_until", {}, ("Q", {"until": [" outside"]}), 0, ("toy", 0, 1))
    assert harness.generate_until([request]) == [" am playing"]
    assert isinstance(harness.sampler, CTCATSESampler)
    assert harness.sampler.span_search.beam == 4
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["event"] for r in records] == ["start", "span_commit", "span_commit", "span_commit", "final"]
    assert records[0]["ctca_alignment"] == "c4" and records[0]["ctca_span_search"]["beam"] == 4


def test_suppression_uses_fused_confidence_and_eos_keeps_schedule():
    sampler, models, config = build_pair("c4")
    vocabulary = sampler.master_tokenizer.get_vocab()
    _, trace = generate(sampler, config, begin_suppress_tokens=[vocabulary[" playing"]])
    assert trace[0]["commits"] == [{"position": 0, "token_id": vocabulary[" am"]}]

    sampler, models, config = build_pair("c4")
    sampler.master_tokenizer.eos_token_id = vocabulary[" outside"]
    models.model_a.rounds[0][0] = (" outside", .999)
    actual, trace = generate(sampler, config)
    assert trace[0]["commits"] == [{"position": 0, "token_id": vocabulary[" outside"]}]
    assert len(trace) == len(models.model_a.calls) == len(models.model_b.calls) == 3
    harness = tse_eval.TSEEvalHarness.__new__(tse_eval.TSEEvalHarness)
    harness.config = replace(config, max_new_tokens=3)
    harness.tokenizer = sampler.master_tokenizer
    assert harness._decode_outputs(actual, [torch.tensor([0])], ({},)) == [""]


def test_shifted_match_passes_through_sampling():
    sampler, models, config = build_pair("c4")
    models.model_a.rounds[0] = [
        (" am", .90), (" playing", .98), (" outside", .76), (" am", .60),
    ]
    models.model_b.rounds[0] = [
        (" am", .95), (" play", .97), ("ing", .98), (" outside", .92),
    ]
    _, trace = generate(sampler, config, max_new_tokens=4, steps=4, block_size=4)
    matches = [match for region in trace[0]["regions"] for match in region["matches"]]
    assert any(match["start"] == (2, 3) and " outside" in match["texts"] for match in matches)
    assert len(trace) == len(models.model_a.calls) == len(models.model_b.calls) == 4


def test_smoke_parses_span_options_and_prints_summary(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["smoke", "--model-a", "test/a", "--model-b", "test/b",
                                    "--ctca", "--ctca-alignment", "c4", "--ctca-span-top-k", "16"])
    args = smoke.parse_args()
    assert args.ctca_alignment == "c4"
    assert SpanSearchConfig.from_options(vars(args)).top_k == 16
    smoke.print_span_trace("canvas", {"canvas": torch.tensor([1])})
    smoke.print_span_trace("span_commit", {"commits": [{"position": 1, "token_id": 2}]})
    assert json.loads(capsys.readouterr().out)["event"] == "span_commit"


def test_no_match_with_finite_probabilities():
    master = TraceTokenizer(["Q", "a", "x", " ?"])
    auxiliary = TraceTokenizer(["Q", "a", "x", " ?"])
    a = NativeModel(master, [[("a", .99)]])
    b = NativeModel(auxiliary, [[("x", .99)]], dream=True)
    sampler = CTCATSESampler(
        a, b, master, auxiliary, "cpu", "cpu", master_id="a", auxiliary_id="b", alignment="c4"
    )
    output, trace = generate(sampler, SimpleNamespace(alpha=.5))
    assert master.decode(output[0, 1:].tolist()) == "aaa"
    assert all(not r["matches"] for t in trace for r in t["regions"])
    assert all(not t["invalid_auxiliary_positions"] for t in trace)


def test_randomized_legal_blocks_are_deterministic():
    rng = torch.Generator().manual_seed(505)
    for trial in range(8):
        size, steps, block = torch.randint(1, 7, (3,), generator=rng).tolist()
        mode = ("c1", "c2", "c3", "c4")[trial % 4]
        runs = []
        for _ in range(2):
            sampler, models, config = build_pair(mode)
            output, trace = generate(sampler, config, max_new_tokens=size, steps=steps, block_size=block)
            assert len(models.model_a.calls) == len(models.model_b.calls) == len(trace)
            assert all(len(item["commits"]) == item["scheduled"] for item in trace)
            positions = [commit["position"] for item in trace for commit in item["commits"]]
            assert sorted(positions) == list(range(size))
            assert sampler.master_tokenizer.mask_token_id not in output[0, 1:].tolist()
            runs.append((output.tolist(), trace))
        assert runs[0] == runs[1]
