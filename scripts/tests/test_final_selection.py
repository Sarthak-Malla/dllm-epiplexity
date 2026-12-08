"""Run with python -m pytest scripts/tests/test_final_selection.py."""

import math

import pytest

from dllm.pipelines.tie import TIESampler, TIESamplerConfig
from tie_helpers import ToyTokenizer, _adapter, _script, script_answers


def test_post_generation_confidence_tie_break():
    first = _adapter()
    second = _adapter("other", first.tokenizer)
    _script(first, strength=1)
    _script(second)
    out = TIESampler([first, second], TIESamplerConfig(7, 2, 2, None)).generate("question")
    assert out.relays == ()
    assert [c.lineage_tcc for c in out.candidates] == [0, 0]
    assert out.selected_index == 1


@pytest.mark.parametrize(
    ("scores", "confidence", "winner"),
    [
        ((0.5, 0.8), (0.80, 0.95), 0),
        ((0.8, 0.5), (0.95, 0.80), 1),
        ((0.5, 0.5), (0.80, 0.95), 1),
        ((0.5, 0.5), (0.95, 0.80), 0),
        ((0.5, 0.5), (0.80, 0.80), 0),
    ],
)
def test_final_selection_prioritizes_lineage_then_top1_and_order(scores, confidence, winner):
    """FIN-05–07, FIN-09–12."""
    a, b = _adapter("A"), _adapter("B")
    tails = {0.5: ("y", "y", "x", "x", "<eos>"), 0.8: tuple("yyyyx")}
    for adapter, token, score, probability in zip((a, b), "ab", scores, confidence):
        odds = probability * (adapter.vocab_size - 1) / (1 - probability)
        script_answers(
            adapter, ["xxxxx", tails[score]], reasoning=token, strength=math.log(odds)
        )
    result = TIESampler([a, b], TIESamplerConfig(8, 5, 2, None)).generate("question")
    assert tuple(candidate.lineage_tcc for candidate in result.candidates) == scores
    assert tuple(candidate.last_top1 for candidate in result.candidates) == pytest.approx(
        confidence
    )
    assert result.selected_index == winner
    assert result.selected is result.candidates[winner]
    assert result.selected.reasoning == ("aa" if winner == 0 else "bb")
    assert result.selected.answer == ("yyxx" if scores[winner] == 0.5 else "yyyyx")


def test_asynchronous_completion_skips_boundary_assessment_and_finishes_tcc():
    """FIN-01–04, FIN-13 and E2E-11."""
    a = _adapter("A")
    b = _adapter("B", ToyTokenizer(expanded=True))
    trace_a = script_answers(a, [("x", "x")] * 5 + [("y", "y")], reasoning="<eos>")
    trace_b = script_answers(b, ["xx"], reasoning="<eos>")
    result = TIESampler([a, b], TIESamplerConfig(7, 2, 2, 5)).generate("question")
    assert len(trace_a) == 6 and len(trace_b) == 5
    assert result.relays == ()
    candidates = result.candidates
    assert [candidate.reasoning for candidate in candidates] == ["", ""]
    assert [candidate.answer for candidate in candidates] == ["xy", "xx"]
    assert [candidate.lineage_tcc for candidate in candidates] == [1, 0]
    assert [candidate.observations for candidate in candidates] == [5, 4]
    assert result.selected is candidates[1]


@pytest.mark.parametrize("valid_model", [False, True])
def test_missing_lineage_ranks_after_valid_tcc_then_falls_back_to_confidence(valid_model):
    """FIN-06–07 fallback."""
    a, b = _adapter("A"), _adapter("B")
    eos = ("<eos>", "<eos>")
    script_answers(a, ["xx", eos], strength=5)
    script_answers(b, ["xx"] if valid_model else ["xx", eos], strength=2)
    result = TIESampler([a, b], TIESamplerConfig(6, 2, 2, None)).generate("question")
    assert result.candidates[0].lineage_tcc is None
    assert result.candidates[1].lineage_tcc == (0 if valid_model else None)
    assert result.selected_index == int(valid_model)
