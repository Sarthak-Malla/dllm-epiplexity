"""Run the CPU controls with python -m pytest scripts/tests/test_tse.py."""

import copy
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dllm.core.samplers import MDLMSampler, MDLMSamplerConfig
from dllm.pipelines.tse.sampler import TSESampler, TSESamplerConfig
from dllm.pipelines.tse.eval import LLaDATSEEvalHarness


class ToyDenoiser:
    device = torch.device("cpu")

    def __init__(self, prefer_b=False, device="cpu"):
        self.calls = []
        self.prefer_b = prefer_b
        self.device = torch.device(device)

    def __call__(self, input_ids, attention_mask):
        self.calls.append(input_ids.clone())
        logits = torch.zeros((*input_ids.shape, 6), device=input_ids.device)
        for row, length in enumerate(attention_mask.sum(dim=1).tolist()):
            start = length - 2
            choices = [[0, 3, 0], [0, 2, 0]]
            if self.prefer_b or input_ids[row, 0] == 4:
                choices = [[0, 0, 6], [0, 7, 0]]
            logits[row, start:length, :3] = torch.tensor(choices, device=input_ids.device)
            # This sample is independent of the other rows and attends to its own canvas.
            if input_ids[row, start] != 5:
                logits[row, start + 1, :3] = torch.tensor([0, 0, 9], device=input_ids.device)
            logits[row, start:length, 3:] = -100
        return SimpleNamespace(logits=logits)


@pytest.fixture
def sampler():
    tokenizer = SimpleNamespace(mask_token_id=5, pad_token_id=0, eos_token_id=0, bos_token_id=3)
    return TSESampler(ToyDenoiser(), tokenizer)


def test_identical_views_match_native_with_two_forward_passes(sampler):
    inputs = [[3], [3, 3]]
    options = dict(max_new_tokens=2, block_size=2, steps=2, return_dict=True)
    native = MDLMSampler(sampler.model, sampler.tokenizer)
    expected = native.sample(inputs, MDLMSamplerConfig(**options))
    sampler.model.calls.clear()
    actual = sampler.sample(inputs, TSESamplerConfig(**options), auxiliary_inputs=inputs)

    assert len(sampler.model.calls) == 4
    for got, want in zip(actual.histories, expected.histories):
        assert got.tolist() == [
            want[i, len(prompt) : len(prompt) + 2].tolist()
            for i, prompt in enumerate(inputs)
        ]


@pytest.mark.parametrize(
    ("position_source", "token_source", "first_commit", "final", "calls"),
    [
        ("a", "a", [1, 5], [1, 2], 2),
        ("b", "b", [5, 1], [2, 1], 2),
        ("a", "fused", [2, 5], [2, 2], 4),
        ("fused", "a", [5, 1], [1, 1], 4),
        ("fused", "fused", [5, 1], [2, 1], 4),
    ],
)
def test_token_and_position_ablation(
    sampler, position_source, token_source, first_commit, final, calls
):
    config = TSESamplerConfig(
        max_new_tokens=2,
        block_size=2,
        steps=2,
        position_source=position_source,
        token_source=token_source,
        return_dict=True,
    )
    result = sampler.sample([[3]], config, auxiliary_inputs=[[4, 4]])
    assert result.histories[1].tolist() == [first_commit]
    assert result.sequences.tolist() == [final]
    assert len(sampler.model.calls) == calls


@pytest.mark.parametrize(("alpha", "first_token"), [(0, 4), (1, 3)])
def test_weight_endpoints_only_run_the_selected_view(sampler, alpha, first_token):
    config = TSESamplerConfig(max_new_tokens=2, steps=2, alpha=alpha)
    sampler.sample([[3]], config, auxiliary_inputs=[[4, 4]])
    assert [call[0, 0].item() for call in sampler.model.calls] == [first_token] * 2


def test_temperature_fusion_runs_both_views(sampler):
    config = TSESamplerConfig(max_new_tokens=2, steps=2, temperature_b=0.5)
    sampler.sample([[3]], config)
    assert len(sampler.model.calls) == 4


@pytest.mark.parametrize(
    ("source", "final", "calls"),
    [("a", [1, 2], (2, 0)), ("b", [2, 1], (0, 2)), ("fused", [2, 1], (2, 2))],
)
def test_cross_checkpoint_dispatch_with_identical_prompts(sampler, source, final, calls):
    sampler.auxiliary_model = ToyDenoiser(prefer_b=True)
    config = TSESamplerConfig(
        max_new_tokens=2, steps=2, position_source=source, token_source=source,
    )
    result = sampler.sample([[3]], config, auxiliary_inputs=[[3]])
    assert result.tolist() == [final]
    assert (len(sampler.model.calls), len(sampler.auxiliary_model.calls)) == calls
    if source == "fused":
        for a, b in zip(sampler.model.calls, sampler.auxiliary_model.calls):
            torch.testing.assert_close(a, b)


def test_cross_checkpoint_requires_two_gpus_before_loading(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="two visible CUDA GPUs"):
        LLaDATSEEvalHarness(pretrained="checkpoint-a", pretrained_b="checkpoint-b")


@pytest.mark.parametrize("separate_checkpoint", [False, True])
def test_fusion_windows_keep_shared_prefix_and_only_run_b_inside_window(sampler, separate_checkpoint):
    if separate_checkpoint:
        sampler.auxiliary_model = ToyDenoiser(prefer_b=True)
    options = dict(max_new_tokens=2, steps=2, return_dict=True)
    primary = [[3]]
    auxiliary = [[3]] if separate_checkpoint else [[4, 4]]
    baseline = sampler.sample(
        primary, TSESamplerConfig(**options, position_source="a", token_source="a"),
        auxiliary_inputs=auxiliary,
    )
    full = sampler.sample(primary, TSESamplerConfig(**options), auxiliary_inputs=auxiliary)
    for window, expected_prefix, flags in (
        ("early", full.histories[1], [True, False]),
        ("late", baseline.histories[1], [False, True]),
    ):
        sampler.model.calls.clear()
        if separate_checkpoint:
            sampler.auxiliary_model.calls.clear()
        trace = []
        result = sampler.sample(
            primary, TSESamplerConfig(**options, fusion_window=window),
            auxiliary_inputs=auxiliary, trace_step=trace.append,
        )
        torch.testing.assert_close(result.histories[1], expected_prefix)
        assert [step["fusion_active"] for step in trace] == flags
        assert ["jsd" in step for step in trace] == flags
        assert [step["progress_bin"] for step in trace] == [0, 5]
        if separate_checkpoint:
            assert len(sampler.model.calls) == 2
            call, = sampler.auxiliary_model.calls
        else:
            assert len(sampler.model.calls) == 3
            call, = (call for call in sampler.model.calls if call[0, 0] == 4)
        fused_step = flags.index(True)
        torch.testing.assert_close(call[:, -2:], result.histories[fused_step])
        for i, step in enumerate(trace):
            assert result.histories[i + 1][0, step["committed_positions"]].tolist() == step["committed_token_ids"]


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA GPUs")
def test_cross_checkpoint_fusion_moves_shared_state_between_gpus(sampler):
    sampler.model = ToyDenoiser(device="cuda:0")
    sampler.auxiliary_model = ToyDenoiser(prefer_b=True, device="cuda:1")
    steps = []
    result = sampler.sample([[3]], TSESamplerConfig(max_new_tokens=2, steps=2), trace_step=steps.append)
    assert result.device == torch.device("cuda:0")
    assert result.tolist() == [[2, 1]]
    assert len(steps) == 2
    for a, b in zip(sampler.model.calls, sampler.auxiliary_model.calls):
        assert a.device == torch.device("cuda:0")
        assert b.device == torch.device("cuda:1")
        torch.testing.assert_close(a.cpu(), b.cpu())


def test_cross_checkpoint_report_uses_fusion_traces_and_archived_scores(tmp_path):
    from dllm.pipelines.tse.trace import summarize_step

    study_script = Path(__file__).resolve().parents[1] / "tse/gsm8k_study.py"
    reporter_class = runpy.run_path(str(study_script))["Reporter"]
    manifest = {
        "doc_ids": [0, 1], "decoding_mode": "full_canvas", "trace_arm": "full_fusion",
        "bin_edges": [], "pilot_overlap_ids": [0],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    a = torch.tensor([[[.9, .1], [.9, .1]]])
    b = a.flip(-1)
    step = summarize_step({"a": a, "b": b, "fused": (a + b) / 2}, torch.tensor([True, True]), 1, 0, False)
    for arm, grades in (("prompt_a", (1, 0)), ("prompt_b", (0, 1)), ("full_fusion", (1, 1))):
        path = tmp_path / arm
        path.mkdir()
        (path / "exit_status").write_text("0\n")
        with (path / "questions.jsonl").open("w") as log:
            for doc_id, correct in enumerate(grades):
                row = {
                    "doc_id": doc_id, "doc_hash": str(doc_id), "arm": arm,
                    "grades": {"flexible-extract": correct, "strict-match": correct},
                    "trace": [step] if arm == "full_fusion" else [],
                }
                log.write(json.dumps(row) + "\n")

    reporter = reporter_class(tmp_path, use_wandb=False)
    assert reporter.update() == (True, [0, 0, 0])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["trace_arm"] == "full_fusion"
    assert summary["bin_edges"] == [step["jsd"]]
    assert summary["comparisons"]["prompt_a"]["n"] == 2
    assert summary["nonpilot"]["comparisons"]["prompt_a"]["fixes"] == 1
    assert summary["nonpilot"]["comparisons"]["prompt_b"]["fixes"] == 0


def test_full_canvas_can_commit_last_position_first_and_suppresses_mask(sampler):
    class MaskBiasedDenoiser(ToyDenoiser):
        def __call__(self, input_ids, attention_mask):
            logits = torch.zeros((*input_ids.shape, 6))
            logits[..., 1] = 1
            logits[:, -1, 1] = 5
            logits[..., 5] = 100
            return SimpleNamespace(logits=logits)

    sampler.model = MaskBiasedDenoiser()
    config = TSESamplerConfig(max_new_tokens=5, steps=5, return_dict=True)
    result = sampler.sample([[3], [3, 3]], config)
    assert result.histories[1][1].tolist() == [5, 5, 5, 5, 1]
    assert result.sequences.tolist() == [[1] * 5, [1] * 5]
    with pytest.raises(ValueError, match="at least one step per block"):
        TSESamplerConfig(max_new_tokens=5, block_size=2, steps=2)


@pytest.mark.parametrize("source, penalty", [("a", 0), ("fused", 0), ("fused", 0.1)])
def test_blockwise_gsm8k_commits_four_tokens_per_step_in_block_order(sampler, source, penalty):
    class LaterPositionDenoiser(ToyDenoiser):
        def __call__(self, input_ids, attention_mask):
            logits = torch.zeros((*input_ids.shape, 6))
            logits[..., 1] = 1 + torch.arange(input_ids.shape[1]) / 256
            self.calls.append(input_ids.clone())
            return SimpleNamespace(logits=logits)

    sampler.model = LaterPositionDenoiser()
    sampler.auxiliary_model = LaterPositionDenoiser()
    trace = []
    config = TSESamplerConfig(
        max_new_tokens=256, steps=64, block_size=16,
        position_source=source, token_source=source,
        disagreement_penalty=penalty,
    )
    output = sampler.sample([[3]], config, trace_step=trace.append, trace_distributions=False)
    assert output.tolist() == [[1] * 256]
    assert len(trace) == len(sampler.model.calls) == 64
    assert len(sampler.auxiliary_model.calls) == (64 if source == "fused" else 0)
    for step, row in enumerate(trace):
        assert len(row["committed_positions"]) == 4
        assert {pos // 16 for pos in row["committed_positions"]} == {step // 4}
        assert row["masks_remaining"] == 256 - step * 4


@pytest.mark.parametrize("log_prob", [False, True])
def test_log_probability_pooling_ranks_slots_by_normalized_geometric_mean(sampler, log_prob):
    class FixedDistributions(ToyDenoiser):
        def __init__(self, first):
            super().__init__()
            self.probabilities = torch.tensor([first, [0.10, 0.81, 0.09]])

        def __call__(self, input_ids, attention_mask):
            self.calls.append(input_ids.clone())
            logits = torch.full((*input_ids.shape, 6), -torch.inf)
            logits[:, -2:, 1:4] = self.probabilities.log()
            logits[..., 5] = 100  # The suppression rule must remove this mask logit.
            return SimpleNamespace(logits=logits)

    sampler.model = FixedDistributions([0.96, 0.03, 0.01])
    sampler.auxiliary_model = FixedDistributions([0.58, 0.12, 0.30])
    trace = []
    config = TSESamplerConfig(max_new_tokens=2, steps=2, log_prob=log_prob)
    result = sampler.sample([[3]], config, trace_step=trace.append, trace_distributions=False)
    assert result.tolist() == [[1, 2]]
    assert trace[0]["committed_positions"] == ([0] if log_prob else [1])
    assert trace[0]["committed_token_ids"] == ([1] if log_prob else [2])
    if log_prob:
        expected = (sampler.model.probabilities[0] * sampler.auxiliary_model.probabilities[0]).sqrt()
        assert trace[0]["committed_fused_confidence"] == pytest.approx(
            [(expected[0] / expected.sum()).item()]
        )
    assert len(sampler.model.calls) == len(sampler.auxiliary_model.calls) == 2


def test_disagreement_penalty_changes_slot_and_keeps_fused_token_and_commit_count(sampler):
    class FixedDistributions(ToyDenoiser):
        def __init__(self, first):
            super().__init__()
            self.probabilities = torch.tensor([first, [0.305, 0.695]])

        def __call__(self, input_ids, attention_mask):
            self.calls.append(input_ids.clone())
            logits = torch.full((*input_ids.shape, 6), -torch.inf)
            logits[:, -2:, 1:3] = self.probabilities.log()
            return SimpleNamespace(logits=logits)

    sampler.model = FixedDistributions([0.9, 0.1])
    sampler.auxiliary_model = FixedDistributions([0.5, 0.5])
    for penalty, first_position, first_token in [(0, 0, 1), (0.1, 1, 2)]:
        trace = []
        config = TSESamplerConfig(max_new_tokens=2, steps=2, disagreement_penalty=penalty)
        result = sampler.sample([[3]], config, trace_step=trace.append, trace_distributions=False)
        assert result.tolist() == [[1, 2]]
        assert [row["committed_positions"] for row in trace] == [
            [first_position], [1 - first_position],
        ]
        assert trace[0]["committed_token_ids"] == [first_token]
        if penalty:
            assert trace[0]["unpenalized_positions"] == [0]
            assert trace[0]["mean_eligible_jsd"] > 0
            assert trace[0]["committed_jsd"] == pytest.approx([0.0], abs=1e-6)
            assert trace[0]["committed_priority"] == pytest.approx([0.695])
    assert len(sampler.model.calls) == len(sampler.auxiliary_model.calls) == 4


@pytest.mark.parametrize("source", ["a", "fused"])
def test_cross_task_trace_reconstructs_canvas_without_extra_passes(sampler, source, tmp_path):
    from lm_eval.api.instance import Instance

    sampler.auxiliary_model = ToyDenoiser(prefer_b=True)

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, prompt):
            return {"input_ids": [3]}

        def decode(self, tokens, **kwargs):
            return " ".join(map(str, tokens))

    harness = object.__new__(LLaDATSEEvalHarness)
    harness.tokenizer = Tokenizer()
    harness.instruction_a = harness.instruction_b = ""
    harness.study = None
    harness.trace_output = tmp_path / "trajectories.jsonl"
    harness.context_limit = 16
    harness.batch_size = 1
    harness.sampler = sampler
    harness.sampler_config = TSESamplerConfig(
        max_new_tokens=2, steps=2, position_source=source, token_source=source,
    )
    request = Instance("generate_until", {"prompt": "example"}, ("example", {}), 0,
                       metadata=("ifeval", 7, 1))
    response, = harness.generate_until([request])
    saved = json.loads(harness.trace_output.read_text())
    assert (saved["task"], saved["doc_id"], saved["response"]) == ("ifeval", 7, response)
    commits = {
        position: token
        for step in saved["trace"]
        for position, token in zip(step["committed_positions"], step["committed_token_ids"])
    }
    assert [commits[i] for i in range(2)] == list(map(int, response.split()))
    assert [step["fusion_active"] for step in saved["trace"]] == [source == "fused"] * 2
    assert len(sampler.model.calls) == 2
    assert len(sampler.auxiliary_model.calls) == (2 if source == "fused" else 0)


def test_chat_prompt_pair_survives_request_copy():
    harness = object.__new__(LLaDATSEEvalHarness)
    harness.instruction_a = "Calculate directly."
    harness.instruction_b = "Check the arithmetic."
    harness.tokenizer = SimpleNamespace(
        apply_chat_template=lambda history, **kwargs: "|".join(
            item["content"] for item in history
        )
    )
    history = [
        {"role": "user", "content": "Example question"},
        {"role": "assistant", "content": "Example response"},
        {"role": "user", "content": "Test question"},
    ]
    rendered = copy.deepcopy(harness.apply_chat_template(history))
    assert rendered == "Example question|Example response|Calculate directly.\n\nTest question"
    assert rendered.auxiliary == "Example question|Example response|Check the arithmetic.\n\nTest question"
    assert history[-1]["content"] == "Test question"


def test_trace_keeps_a_commits_and_excludes_filled_positions(sampler):
    config = TSESamplerConfig(
        max_new_tokens=2, block_size=2, steps=2,
        position_source="a", token_source="a",
    )
    a, b = [[3]], [[4, 4]]
    expected = sampler.sample(a, config, auxiliary_inputs=b)
    steps = []
    traced = sampler.sample(
        a, config, auxiliary_inputs=b, trace_step=steps.append, trace_details=True,
    )
    assert torch.equal(traced, expected)
    assert [step["masks_remaining"] for step in steps] == [2, 1]
    assert [step["fraction_filled"] for step in steps] == [0, .5]
    assert steps[0]["changes"]["a"] == {
        "positions_added": 1, "positions_removed": 1, "tokens_changed": 0,
    }
    assert steps[0]["distributions"]
    assert all(step["jsd"] == pytest.approx(step["top32_jsd"], abs=1e-6) for step in steps)

    steps.clear()
    sampler.sample(a, config, auxiliary_inputs=a, trace_step=steps.append)
    assert all(step["jsd"] == step["top32_jsd"] == 0 for step in steps)
    assert all(step["top_token_disagreement"] == 0 for step in steps)


def test_top32_uses_shared_support_and_a_tail_bucket():
    from dllm.pipelines.tse.trace import summarize_step

    a = torch.zeros(1, 2, 80)
    b = torch.zeros_like(a)
    a[0, 0, :32] = .9 / 32
    b[0, 0, :32] = .9 / 32
    a[0, 0, 32:42] = .1 / 10
    b[0, 0, 42:52] = .1 / 10
    a[0, 1, 0] = 1
    b[0, 1, 1] = 1
    result = summarize_step(
        {"a": a, "b": b, "fused": (a + b) / 2},
        torch.tensor([True, False]), 1, 0, False,
    )
    assert result["jsd"] == pytest.approx(.1 * torch.log(torch.tensor(2.)).item())
    assert result["top32_jsd"] == 0
    assert result["top32_union_mass_a"] == pytest.approx(.9)
    assert result["top32_union_mass_b"] == pytest.approx(.9)
    assert result["top_token_disagreement"] == 0


def test_decile_boundaries_and_early_disagreement():
    from dllm.pipelines.tse.trace import summarize_step

    study_script = Path(__file__).resolve().parents[1] / "tse/gsm8k_study.py"
    early_disagreement = runpy.run_path(str(study_script))["early_disagreement"]

    a = torch.tensor([.9, .1]).expand(1, 40, 2)
    b = a.flip(-1)
    distributions = {"a": a, "b": b, "fused": (a + b) / 2}
    trace = [
        summarize_step(distributions, torch.arange(40) >= filled, 1, step, False)
        for step, filled in enumerate((0, 3, 4, 36, 39))
    ]
    assert [row["progress_bin"] for row in trace] == [0, 0, 1, 9, 9]
    trace[1]["jsd"] = 0.1
    trace[2]["jsd"] = 0.5
    assert early_disagreement(trace) == pytest.approx((trace[0]["jsd"] + 0.1) / 2)


def test_study_scoring_preserves_full_response_on_failed_extraction():
    from lm_eval.api.instance import Instance
    from lm_eval.filters import build_filter_ensemble

    from dllm.pipelines.tse.study import score_response

    task = SimpleNamespace(
        _filters=[
            build_filter_ensemble("flexible-extract", [
                ("regex", {"regex_pattern": r"([0-9]+)", "group_select": -1}),
                ("take_first", None),
            ]),
        ],
        process_results=lambda doc, values: {"exact_match": float(values[0] == doc["target"])},
    )
    request = Instance("generate_until", {"target": "12"}, ("prompt", {}), 0)
    text = "First add 5 and 7.\nThe answer is 12."
    answers, grades = score_response(task, request, text)
    assert answers == {"flexible-extract": "12"}
    assert grades == {"flexible-extract": 1.0}
    answers, grades = score_response(task, request, "I could not solve it.")
    assert answers == {"flexible-extract": "[invalid]"}
    assert grades == {"flexible-extract": 0.0}
    assert request.resps == []
