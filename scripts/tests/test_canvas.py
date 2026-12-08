"""Run with python -m pytest scripts/tests/test_canvas.py."""

from types import SimpleNamespace

import pytest

from tie_helpers import ToyTokenizer, _adapter


@pytest.mark.parametrize(
    ("name", "checkpoint", "shifted"),
    [
        ("llada", "GSAI-ML/LLaDA-8B-Instruct", False),
        ("dream", "Dream-org/Dream-v0-Instruct-7B", True),
    ],
)
def test_adapter_uses_checkpoint_revision_for_tokenizer(
    monkeypatch, name, checkpoint, shifted
):
    import dllm.utils
    from dllm.pipelines.tie.adapter import load_adapter

    tokenizer = ToyTokenizer()
    tokenizer.model_max_length = 128
    model = SimpleNamespace(
        config=SimpleNamespace(_commit_hash="resolved", max_position_embeddings=256)
    )
    model.eval = lambda: model

    def get_model(arguments, *, device_map, revision):
        assert arguments.model_name_or_path.endswith(checkpoint)
        assert device_map == {"": "cuda:1"}
        assert revision == "requested"
        return model

    def get_tokenizer(arguments, *, revision):
        assert revision == "resolved"
        return tokenizer

    monkeypatch.setattr(dllm.utils, "get_model", get_model)
    monkeypatch.setattr(dllm.utils, "get_tokenizer", get_tokenizer)
    adapter = load_adapter(name, "cuda:1", "requested")
    assert adapter.right_shift_logits is shifted
    assert adapter.context_limit == 128


@pytest.mark.parametrize("expanded", [False, True], ids=["single-token", "multi-token"])
def test_canvas_native_regions_and_budgets(expanded):
    """CAN-01–05, CAN-07, CAN-09."""
    tokenizer = ToyTokenizer(expanded=expanded)
    adapter = _adapter(tokenizer=tokenizer)
    canvas = adapter.initialize_canvas("question", 10, 3)
    delimiter_size = 2 if expanded else 1
    assert adapter.mask_id == tokenizer.mask_token_id
    assert adapter.eos_id == tokenizer.eos_token_id
    assert canvas.prompt.tolist() == [tokenizer.get_vocab()["<p>"]]
    assert canvas.ids[canvas.reasoning].tolist() == [adapter.mask_id] * (7 - delimiter_size)
    assert canvas.delimiter.numel() == delimiter_size
    assert adapter.decode(canvas.delimiter.tolist()) == "\nAnswer:"
    assert canvas.ids[canvas.answer].tolist() == [adapter.mask_id] * 3
    assert canvas.reasoning == slice(1, 8 - delimiter_size)
    assert canvas.answer == slice(8, 11)
    assert canvas.ids.numel() == 11


def test_coding_preset_uses_frozen_python_fence():
    """CAN-08."""
    from dllm.pipelines.tie import TIESampler, TIESamplerConfig
    from tie_helpers import script_answers

    adapter = _adapter()
    config = TIESamplerConfig.for_code(generation_length=12, answer_slots=10)
    inputs = script_answers(adapter, ["x" * 10])
    TIESampler([adapter], config).generate("python function")
    assert len(inputs) == 11
    assert all(adapter.decode([ids[2]]) == "\n```python\n" for ids in inputs)
    assert all(adapter.decode([ids[0]]) == "<p>" for ids in inputs)
