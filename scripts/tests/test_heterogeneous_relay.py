"""Run with python -m pytest scripts/tests/test_heterogeneous_relay.py."""

import pytest

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from dllm.pipelines.tie.canvas import Canvas
from dllm.pipelines.tie.relay import relay_canvas
from dllm.pipelines.tie.sampler import _Trajectory
from dllm.pipelines.tie.tcc import TrajectoryScore
from tie_helpers import ToyTokenizer, _adapter, _script, make_canvas, token_ids


def test_native_relay_expands_contracts_and_checks_limits():
    source = _adapter()
    target = _adapter("dream", ToyTokenizer(expanded=True))
    first = source.initialize_canvas("question", 7, 2)
    second = target.initialize_canvas("question", 7, 2)
    first.ids[first.reasoning.start] = source.encode("ab")[0]
    first.ids[first.reasoning.stop - 1] = source.eot_id
    first.ids[first.answer.start] = source.eos_id
    converted = relay_canvas(first, source, second, target)
    assert converted.ids[converted.reasoning].tolist() == [
        *target.encode("ab"), target.mask_id, target.mask_id, target.eot_id
    ]
    assert converted.ids[converted.answer].tolist() == [target.eos_id, target.mask_id]
    assert converted.prompt.tolist() == second.prompt.tolist()
    assert converted.delimiter.tolist() == second.delimiter.tolist()
    assert relay_canvas(converted, target, first, source).ids.tolist() == first.ids.tolist()
    identical = relay_canvas(first, source, first, source)
    identical.ids[identical.answer.start] = source.mask_id
    assert first.ids[first.answer.start] == source.eos_id
    target.context_limit = len(second.ids)
    with pytest.raises(ValueError, match="exceeds context"):
        relay_canvas(first, source, second, target)


def test_failed_conversion_keeps_all_trajectories_intact():
    source = _adapter()
    target = _adapter("dream", ToyTokenizer(expanded=True))
    first = source.initialize_canvas("question", 7, 2)
    second = target.initialize_canvas("question", 7, 2)
    first.ids[first.reasoning.start] = source.encode("ab")[0]
    leader = _Trajectory(first, 5, TrajectoryScore(interval_observations=1))
    follower = _Trajectory(second, 5)
    target.decode = lambda ids: "different"
    with pytest.raises(ValueError, match="step 2.*reasoning.*faithfully"):
        TIESampler([source, target])._relay([leader, follower], 2)
    assert leader.canvas is first and follower.canvas is second
    assert leader.score.interval_observations == 1


def test_relay_preserves_partial_utf8_bytes():
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    from dllm.pipelines.dream.models.tokenization_dream import bytes_to_unicode

    alphabet = bytes_to_unicode()
    tokens = list(alphabet.values()) + ["<mask>", "<eos>"]

    def byte_tokenizer(tokens):
        backend = Tokenizer(models.BPE({t: i for i, t in enumerate(tokens)}, []))
        backend.decoder = decoders.ByteLevel()
        return PreTrainedTokenizerFast(
            tokenizer_object=backend, eos_token="<eos>", mask_token="<mask>"
        )

    source = _adapter(tokenizer=byte_tokenizer(tokens))
    target = _adapter("dream", byte_tokenizer(list(reversed(tokens))))
    prefix, suffix = [alphabet[byte] for byte in "é".encode()]

    def native_ids(adapter, symbols):
        return adapter.tensor(adapter.tokenizer.convert_tokens_to_ids(symbols))

    winner = Canvas.build(
        source.tensor([0]), native_ids(source, [prefix, "<mask>", suffix]),
        source.tensor([1]), source.tensor([source.mask_id])
    )
    recipient = Canvas.build(
        target.tensor([0]), target.tensor([target.mask_id] * 3),
        target.tensor([1]), target.tensor([target.mask_id])
    )
    converted = relay_canvas(winner, source, recipient, target)
    assert converted.ids[converted.reasoning].tolist() == native_ids(
        target, [prefix, "<mask>", suffix]
    ).tolist()


def test_heterogeneous_relay_preserves_winner_remaining_budget():
    """HET-10, HET-15–16 and E2E-08."""
    first = _adapter()
    second = _adapter("dream", ToyTokenizer(expanded=True))
    render = second.tokenizer.apply_chat_template
    second.tokenizer.apply_chat_template = lambda *args, **kwargs: (
        render(*args, **kwargs) + token_ids(second, ["q"])
    )
    trace_a = _script(first)
    trace_b = _script(second)
    out = TIESampler([first, second], TIESamplerConfig(7, 2, 2, 2)).generate("question")
    assert out.relays[0].winner == 0
    assert out.relays[0].canvas_lengths == (8, 10)
    assert out.relays[0].remaining_masks == (4, 4)
    assert [c.forwards for c in out.candidates] == [6, 6]
    assert all(ids[:2] == token_ids(second, ["<p>", "q"]) for ids in trace_b)
    assert first.decode(trace_a[2][1:3]) == second.decode(trace_b[2][2:4]) == "yy"
    assert [c.answer for c in out.candidates] == ["yy", "yy"]


def test_bidirectional_relays_preserve_spans_and_resume_block_schedule():
    """HET-01–08, HET-10–12, HET-14–17, HET-19–20."""
    from tie_helpers import _logits

    compact = _adapter("A")
    expanded = _adapter("B", ToyTokenizer(expanded=True))
    first = make_canvas(
        compact, ["ab", "<mask>", "<mask>", "\n", " ", " ", "return", " "],
        ["<eos>", "<mask>", "你", "好", "<eot>"],
    )
    second = make_canvas(expanded, ["<mask>"], ["<mask>"], prompt=("<p>", "q"))
    expected_reasoning = ["a", "b", "<mask>", "<mask>", "\n", " ", " ", "return", " "]
    expected_answer = ["<eos>", "<mask>", "你", "好", "<eot>"]
    for _ in range(3):
        current = relay_canvas(first, compact, second, expanded)
        assert len(current.ids) == len(first.ids) + 3
        assert current.prompt.tolist() == second.prompt.tolist()
        assert current.delimiter.tolist() == second.delimiter.tolist()
        assert current.ids[current.reasoning].tolist() == token_ids(expanded, expected_reasoning)
        assert current.ids[current.answer].tolist() == token_ids(expanded, expected_answer)
        restored = relay_canvas(current, expanded, first, compact)
        assert restored.ids.tolist() == first.ids.tolist()
        first = restored
    copied = current.ids.clone()
    state = _Trajectory(current, 3)
    positions = current.commitment_positions(expanded.mask_id, block_size=3)
    assert positions.tolist() == [current.reasoning.start + 2]
    expanded.forward = lambda canvas: _logits(
        token_ids(expanded, ["x"] * len(canvas.ids)), expanded.vocab_size
    )
    TIESampler([expanded], TIESamplerConfig(block_size=3))._step(expanded, state)
    copied[positions] = token_ids(expanded, ["x"])[0]
    assert current.ids.tolist() == copied.tolist()
    assert state.remaining == 2


@pytest.mark.parametrize("visible", ["x", "你"])
def test_relay_rejects_visible_span_encoded_as_reserved_token(visible):
    """HET-09, HET-17–18."""
    first = _adapter()
    second = _adapter("dream", ToyTokenizer(expanded=True))
    source = make_canvas(first, [visible], ["<mask>"])
    recipient = make_canvas(second, ["<mask>"], ["<mask>"])
    second.encode = lambda _: [second.eos_id]
    with pytest.raises(ValueError, match=f"cannot faithfully convert visible span '{visible}'"):
        relay_canvas(source, first, recipient, second)


def test_heterogeneous_relay_preserves_leading_and_trailing_spaces():
    """HET-07."""
    first = _adapter()
    second = _adapter("dream", ToyTokenizer(expanded=True))
    source = make_canvas(first, [" ", "hello", " "], ["<mask>"])
    recipient = make_canvas(second, ["<mask>"], ["<mask>"])
    converted = relay_canvas(source, first, recipient, second)
    assert second.decode(converted.ids[converted.reasoning].tolist()) == " hello "
