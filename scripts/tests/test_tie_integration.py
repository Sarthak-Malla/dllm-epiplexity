"""Run with python -m pytest scripts/tests/test_tie_integration.py."""

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from tie_helpers import ToyTokenizer, _adapter, _script, script_answers, token_ids


def test_homogeneous_tcc_selection_and_final_round():
    """E2E-03 and intermediate relay before the final decoding round."""
    first = _adapter()
    second = _adapter("other", first.tokenizer)
    a = _script(first, fluctuate=True)
    b = _script(second)
    out = TIESampler([first, second], TIESamplerConfig(7, 2, 2, 2)).generate("question")
    assert out.relays[0].interval_tcc == (1, 0)
    assert out.relays[0].winner == 1
    assert a[2] == b[2]
    assert [r.step for r in out.relays] == [2, 4]
    assert [c.forwards for c in out.candidates] == [6, 6]
    assert out.candidates[1].observations == 3
    assert out.selected.model == "other"


def test_empty_scores_and_asynchronous_completion():
    """E2E-07, E2E-11 and deterministic all-invalid fallback."""
    first = _adapter()
    second = _adapter("dream", ToyTokenizer(expanded=True))
    _script(first, eos=True)
    _script(second, eos=True)
    out = TIESampler([first, second], TIESamplerConfig(7, 2, 2, 2)).generate("question")
    assert all(r.winner is None for r in out.relays)
    assert [r.step for r in out.relays] == [2, 4]
    assert [c.forwards for c in out.candidates] == [6, 5]
    assert all(c.lineage_tcc is None for c in out.candidates)
    assert out.selected_index == 0


def test_iterative_recovery_alternates_leaders_and_returns_final_winner():
    """SEL-07, HIS-08, INT-05, INT-12 and E2E-04–05, E2E-13."""
    a, b = _adapter("A"), _adapter("B")
    trace_a = script_answers(
        a, ["xxxx", "yxxx", "yxxx", "yxxx",
            "xxxx", "yyyy", "yyyy", "yyyy",
            "xxxx", "yxxx", "yxxx", "yxxx",
            "xxxx", "yyyy", "yyyy", "yyyy"],
        reasoning="a",
    )
    trace_b = script_answers(
        b, ["xxxx", "yyyx", "yyyx", "yyyx",
            "xxxx", "yxxx", "yxxx", "yxxx",
            "xxxx", "yyxx", "yyxx", "yyxx",
            "bbbb", "bbbb", "bbbb", "bbbb"],
        reasoning="b",
    )
    result = TIESampler([a, b], TIESamplerConfig(17, 4, 4, 4)).generate("question")
    assert [event.step for event in result.relays] == [4, 8, 12]
    assert [event.interval_tcc for event in result.relays] == [(0.25, 0.75), (1, 0.25), (0.25, 0.5)]
    assert [result.candidates[event.winner].model for event in result.relays] == ["A", "B", "A"]
    assert [len(trace_a), len(trace_b)] == [16, 16]
    for event, trace, token in zip(result.relays, [trace_a, trace_b, trace_a], "aba"):
        step = event.step
        expected = trace[step - 1].copy()
        expected[1 + expected[1:13].index(a.mask_id)] = token_ids(a, [token])[0]
        assert trace_a[step] == trace_b[step] == expected
    assert [candidate.lineage_tcc for candidate in result.candidates] == [1.75, 0.75]
    assert result.selected.model == "B"
    assert result.selected.reasoning == "aaaabbbbaaaa"
    assert result.selected.answer == "bbbb"


def test_three_models_all_decode_and_receive_the_same_winner():
    """DEC-14, SEL-08 and E2E-09."""
    adapters = [_adapter(name) for name in "ABC"]
    traces = [
        script_answers(adapter, snapshots, reasoning=reasoning)
        for adapter, snapshots, reasoning in zip(
            adapters, [["xx", "yy"] * 4, ["xx", "xy"] * 4, ["xx"]], ["a", "b", "x"]
        )
    ]
    result = TIESampler(adapters, TIESamplerConfig(9, 2, 2, 2)).generate("question")
    assert [event.winner for event in result.relays] == [2, 2, 2]
    assert [candidate.forwards for candidate in result.candidates] == [8, 8, 8]
    for event in result.relays:
        step = event.step
        assert [trace[step] for trace in traces] == [traces[2][step]] * 3
    assert len({tuple(trace[1]) for trace in traces}) == 3


def test_identical_models_match_standalone_independent_decoding():
    """E2E-01–02, E2E-10, E2E-15 and SEL-06."""
    a, b = _adapter("A"), _adapter("B")
    single = script_answers(a, ["bb"], reasoning="a")
    baseline = TIESampler([a], TIESamplerConfig(9, 2, 2, None)).generate("question")
    expected = baseline.selected
    single_with_relay_config = script_answers(a, ["bb"], reasoning="a")
    only_a = TIESampler([a], TIESamplerConfig(9, 2, 2, 2)).generate("question")
    assert only_a == baseline
    assert single_with_relay_config == single
    for interval in (2, 8):
        first = script_answers(a, ["bb"], reasoning="a")
        second = script_answers(b, ["bb"], reasoning="a")
        result = TIESampler([a, b], TIESamplerConfig(9, 2, 2, interval)).generate("question")
        assert result.selected.model == expected.model
        assert result.selected.reasoning == expected.reasoning
        assert result.selected.answer == expected.answer
        assert result.selected.lineage_tcc == expected.lineage_tcc
        assert first == second == single
        assert [e.winner for e in result.relays] == ([0] * 3 if interval == 2 else [])


def test_successive_requests_restart_models_and_history():
    """HIS-10 and E2E-14."""
    adapters = [_adapter("A"), _adapter("B")]
    sampler = TIESampler(adapters, TIESamplerConfig(9, 2, 2, 2))
    inputs = []
    for adapter in adapters:
        previous = adapter.initialize_canvas

        def initialize(prompt, *args, build=previous):
            canvas = build(prompt, *args)
            if prompt == "second":
                canvas.ids[0] = token_ids(adapters[0], ["q"])[0]
            return canvas

        adapter.initialize_canvas = initialize
        inputs.append(script_answers(adapter, ["xx", "yy"] * 4 + ["bb"] * 8, reasoning="a"))
    first = sampler.generate("first")
    second = sampler.generate("second")
    assert first.selected.lineage_tcc > 0
    assert second.selected.lineage_tcc == 0
    assert second.selected.answer == "bb"
    assert second.selected.reasoning == "a" * 6
    assert [e.winner for e in second.relays] == [0, 0, 0]
    for adapter, trace in zip(adapters, inputs):
        assert trace[0][0] == token_ids(adapter, ["<p>"])[0]
        assert trace[8][0] == token_ids(adapter, ["q"])[0]
        assert trace[8][1:] == trace[0][1:]


def test_relay_restores_masks_when_loser_commits_a_different_position():
    """REL-06 and E2E-06 through the controller."""
    from tie_helpers import _logits

    a, b = _adapter("A"), _adapter("B")
    trace = script_answers(a, ["xx"], reasoning="a")
    b_trace = []

    def forward(canvas):
        b_trace.append(canvas.ids.tolist())
        logits = _logits(token_ids(b, ["b"] * len(canvas.ids)), b.vocab_size)
        if len(b_trace) < 3:
            logits[canvas.reasoning.start + 2 : canvas.reasoning.start + 4] *= 2
        logits[canvas.answer] = _logits(
            token_ids(b, "xx" if len(b_trace) == 1 else "yy"), b.vocab_size
        )
        return logits

    b.forward = forward
    result = TIESampler([a, b], TIESamplerConfig(7, 2, 4, 2)).generate("question")
    committed_index = 3
    assert result.relays[0].winner == 0
    assert b_trace[1][committed_index] == token_ids(b, ["b"])[0]
    assert b_trace[2][committed_index] == b.mask_id
    assert b_trace[2] == trace[2]
