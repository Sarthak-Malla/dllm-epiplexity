"""Run with python -m pytest scripts/tests/test_tie.py."""

import pytest

from dllm.pipelines.tie.sampler import Candidate, TIEResult


def test_lm_eval_matches_direct_answer_region_scorer(monkeypatch):
    from datasets import Dataset
    from lm_eval.api.task import ConfigurableTask

    from dllm.pipelines.tie.eval import _summarize, evaluate
    from dllm.pipelines.tie.gsm8k import TASK_NAME, make_task, score_answer

    docs = [
        {"question": "first", "answer": "work #### 4"},
        {"question": "second", "answer": "work #### 9"},
        {"question": "third", "answer": "work #### -1,000.0"},
    ]

    def download(self, *args, **kwargs):
        self.dataset = {"test": Dataset.from_list(docs)}

    monkeypatch.setattr(ConfigurableTask, "download", download)
    answers = {"first": ("99", "4"), "second": ("9", ""), "third": ("1", "−$1,000.")}

    class FakeSampler:
        def generate(self, prompt):
            assert "reasoning before" in prompt and "final number after Answer:" in prompt
            reasoning, answer = answers[prompt.split()[-1]]
            candidate = Candidate("llada", reasoning, answer, None, 0, None, 2)
            return TIEResult((candidate,), 0, ())

    results = evaluate(FakeSampler(), make_task())
    rows = results["samples"][TASK_NAME]
    for row, doc in zip(rows, docs):
        assert row["tie"]["candidates"][0]["reasoning"] == answers[doc["question"]][0]
        direct = score_answer(doc, [answers[doc["question"]][1]])
        assert {k: row[k] for k in direct} == direct
    summary = _summarize(rows)
    assert summary["accuracy_percent"] == pytest.approx(200 / 3)
    assert summary["parse_failures"] == 1
    assert summary["forward_passes"] == {"llada": 6}
    shard = evaluate(FakeSampler(), make_task(), indices=[2])
    [sample] = shard["samples"][TASK_NAME]
    assert sample["doc_id"] == 2
    assert sample["tie"]["candidates"][0]["answer"] == "−$1,000."


def test_report_combines_matching_shards_and_rejects_overlap(tmp_path):
    import json

    from dllm.pipelines.tie.adapter import CHECKPOINTS, DELIMITER
    from dllm.pipelines.tie.eval import _compare

    paths = []
    for mode in ("llada", "dream", "post", "tie"):
        models = [mode] if mode in ("llada", "dream") else ["llada", "dream"]
        for index in (4, 2):
            sample = {
                "doc_id": index,
                "doc_hash": str(index),
                "exact_match": int(index == 2),
                "parse_failure": 0,
                "tie": {
                    "wall_seconds": 1,
                    "candidates": [{"model": name, "forwards": 3} for name in models],
                    "relays": [],
                },
            }
            run = {
                "mode": mode,
                "prompt": "prompt",
                "sampler": {"answer_slots": 16, "interval": 16 if mode == "tie" else None},
                "models": {
                    name: {"model": CHECKPOINTS[name], "revision": name}
                    for name in models
                },
                "lm_eval": {"samples": {"tie_gsm8k": [sample]}},
            }
            if index == 2:
                run["sampler"].update(delimiter=DELIMITER, answer_scoring_limit=None)
            path = tmp_path / f"{mode}-{index}.json"
            path.write_text(json.dumps(run))
            paths.append(path)
    comparison = _compare(paths)
    assert comparison["full_test"] is False
    assert comparison["comparison"]["tie"]["accuracy_percent"] == 50
    assert comparison["comparison"]["tie"]["forward_passes"] == {"llada": 6, "dream": 6}
    with pytest.raises(ValueError, match="overlapping"):
        _compare([*paths, paths[0]])


def test_wandb_logs_all_aggregate_metrics_and_resumes_by_result(monkeypatch, tmp_path):
    import json
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    from dllm.pipelines.tie.wandb_logging import log_result

    result = {
        "mode": "tie",
        "sampler": {"interval": 16},
        "models": {"llada": {"device": "cuda:0"}, "dream": {"device": "cuda:1"}},
        "summary": {
            "accuracy_percent": 75,
            "examples": 4,
            "relay_count": 8,
            "forward_passes": {"llada": 32, "dream": 32},
        },
        "lm_eval": {"samples": {"tie_gsm8k": ["local only"]}},
    }
    path = tmp_path / "tie_gsm8k_42.json"
    path.write_text(json.dumps(result))
    calls = []

    def init(**kwargs):
        run = SimpleNamespace(summary={})
        calls.append((kwargs, run))
        return nullcontext(run)

    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(init=init))
    log_result(path)
    log_result(path)
    settings, run = calls[0]
    assert (settings["entity"], settings["project"]) == ("reproduction", "tie")
    assert settings["resume"] == "allow"
    assert settings["id"] == calls[1][0]["id"]
    assert settings["name"] == "tie-gsm8k-42"
    assert settings["config"]["models"] == result["models"]
    assert settings["config"]["sampler"] == result["sampler"]
    assert "lm_eval" not in settings["config"]
    assert run.summary == {
        "gsm8k/accuracy_percent": 75,
        "gsm8k/examples": 4,
        "gsm8k/relay_count": 8,
        "gsm8k/forward_passes/llada": 32,
        "gsm8k/forward_passes/dream": 32,
    }


def test_eval_cli_passes_decoding_hyperparameters_to_sampler(monkeypatch, tmp_path):
    import json
    import sys
    from types import SimpleNamespace

    import torch

    from dllm.pipelines.tie import eval as tie_eval

    output = tmp_path / "evaluation.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tie.eval", "--mode", "tie", "--devices", "cpu", "cpu",
            "--max-new-tokens", "96", "--block-size", "8", "--tokens-per-step", "1",
            "--output", str(output),
        ],
    )
    monkeypatch.setattr(tie_eval, "make_task", lambda: object())
    monkeypatch.setattr(
        tie_eval,
        "load_adapter",
        lambda name, device, revision: SimpleNamespace(
            name=name,
            device=torch.device(device),
            model=SimpleNamespace(config=SimpleNamespace(), dtype=torch.bfloat16),
        ),
    )

    def evaluate(sampler, task, *, limit, indices):
        assert sampler.config.generation_length == 96
        assert sampler.config.block_size == 8
        assert sampler.config.tokens_per_step == 1
        sample = {
            "exact_match": 1,
            "parse_failure": 0,
            "tie": {
                "wall_seconds": 0.1,
                "candidates": [{"model": name, "forwards": 1} for name in ("llada", "dream")],
                "relays": [],
            },
        }
        return {"samples": {tie_eval.TASK_NAME: [sample]}}

    monkeypatch.setattr(tie_eval, "evaluate", evaluate)
    tie_eval.main()
    logged = json.loads(output.read_text())["sampler"]
    assert (logged["generation_length"], logged["block_size"], logged["tokens_per_step"]) == (96, 8, 1)


@pytest.mark.parametrize("second_gpu_available", [True, False])
def test_cuda_preflight_checks_requested_devices(
    monkeypatch, capsys, second_gpu_available
):
    from types import SimpleNamespace

    from dllm.pipelines.tie import eval as tie_eval

    requested = []

    def device_properties(device):
        requested.append(device)
        if device == "cuda:1" and not second_gpu_available:
            raise RuntimeError("invalid device ordinal")
        return SimpleNamespace(name=f"GPU for {device}")

    monkeypatch.setenv("SLURM_JOB_GPUS", "2,3")
    monkeypatch.setenv("SLURM_STEP_GPUS", "2,3" if second_gpu_available else "2")
    monkeypatch.setattr(tie_eval.torch.cuda, "get_device_properties", device_properties)
    if second_gpu_available:
        tie_eval._check_cuda_devices(["cuda:0", "cuda:1", "cuda:0"])
    else:
        with pytest.raises(ValueError, match="cuda:1.*invalid device ordinal"):
            tie_eval._check_cuda_devices(["cuda:0", "cuda:1"])
    assert requested == ["cuda:0", "cuda:1"]
    assert "SLURM_JOB_GPUS=2,3" in capsys.readouterr().out


def test_eval_exits_before_loading_models_when_cuda_check_fails(
    monkeypatch, tmp_path, capsys
):
    import sys

    from dllm.pipelines.tie import eval as tie_eval

    def unavailable(device):
        raise tie_eval.torch.cuda.DeferredCudaCallError("invalid device ordinal")

    def unexpected_load(*args, **kwargs):
        pytest.fail("Checkpoint loading must follow the CUDA preflight")

    monkeypatch.setattr(tie_eval.torch.cuda, "get_device_properties", unavailable)
    monkeypatch.setattr(tie_eval, "load_adapter", unexpected_load)
    monkeypatch.setattr(tie_eval, "make_task", unexpected_load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "tie.eval", "--mode", "tie", "--devices", "cuda:0", "cuda:1",
            "--output", str(tmp_path / "unused.json"),
        ],
    )
    with pytest.raises(SystemExit) as result:
        tie_eval.main()
    assert result.value.code == 2
    assert "Cannot initialize requested device cuda:0" in capsys.readouterr().err
