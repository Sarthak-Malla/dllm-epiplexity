"""Run the CPU controls with python -m pytest scripts/tests/test_tse.py."""

import copy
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

    def __init__(self):
        self.calls = []

    def __call__(self, input_ids, attention_mask):
        self.calls.append(input_ids.clone())
        logits = torch.zeros((*input_ids.shape, 6))
        for row, length in enumerate(attention_mask.sum(dim=1).tolist()):
            start = length - 2
            choices = [[0, 3, 0], [0, 2, 0]]
            if input_ids[row, 0] == 4:
                choices = [[0, 0, 6], [0, 7, 0]]
            logits[row, start:length, :3] = torch.tensor(choices)
            # This sample is independent of the other rows and attends to its own canvas.
            if input_ids[row, start] != 5:
                logits[row, start + 1, :3] = torch.tensor([0, 0, 9])
            logits[row, start:length, 3:] = -100
        return SimpleNamespace(logits=logits)


@pytest.fixture
def sampler():
    tokenizer = SimpleNamespace(mask_token_id=5, pad_token_id=0, eos_token_id=0, bos_token_id=3)
    return TSESampler(ToyDenoiser(), tokenizer)


def test_identical_views_match_native_and_reuse_forward_pass(sampler):
    inputs = [[3], [3, 3]]
    options = dict(max_new_tokens=2, block_size=2, steps=2, return_dict=True)
    native = MDLMSampler(sampler.model, sampler.tokenizer)
    expected = native.sample(inputs, MDLMSamplerConfig(**options))
    sampler.model.calls.clear()
    actual = sampler.sample(inputs, TSESamplerConfig(**options), auxiliary_inputs=inputs)

    assert len(sampler.model.calls) == 2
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


def test_temperature_only_uses_one_forward_per_step(sampler):
    config = TSESamplerConfig(max_new_tokens=2, steps=2, temperature_b=0.5)
    sampler.sample([[3]], config)
    assert len(sampler.model.calls) == 2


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
    with pytest.raises(ValueError, match="block_size must equal max_new_tokens"):
        TSESamplerConfig(max_new_tokens=5, block_size=2)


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
