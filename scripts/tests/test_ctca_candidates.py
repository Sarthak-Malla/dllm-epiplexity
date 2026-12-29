"""Run python -m pytest scripts/tests/test_ctca_candidates.py for SA-CTCA discovery."""

from dataclasses import replace
from itertools import product
from math import exp, log

import pytest
import torch

from dllm.pipelines.tse.ctca.candidates import discover_candidates
from dllm.pipelines.tse.ctca.native import (
    MaskRegion, NativeRows, SpanSearchConfig, position_candidates,
)
from test_ctca import ToyTokenizer


def tokenizer(pieces):
    return ToyTokenizer([*pieces, "#", "_"], mask_token="#", pad_token="_")


def native(master, auxiliary, config, regions=None, boundaries=()):
    positions = torch.zeros(len(master), 2, dtype=torch.long)
    return NativeRows(
        master, auxiliary,
        position_candidates(master, [], config.top_k),
        position_candidates(auxiliary, [], config.top_k),
        positions, positions, regions or (MaskRegion(0, 0, 0, slice(0, len(master))),),
        (), boundaries,
    )


def find(master, auxiliary, a, b, config=SpanSearchConfig(), **kwargs):
    rows = native(torch.tensor(a, dtype=torch.float64), torch.tensor(b, dtype=torch.float64),
                  config, **kwargs)
    return discover_candidates(rows, master, auxiliary, config)


@pytest.mark.parametrize("master,auxiliary", list(product(
    [("abc",), ("a", "bc"), ("a", "b", "c")], repeat=2
)))
def test_every_arity(master, auxiliary):
    edge_sets = find(tokenizer(master), tokenizer(auxiliary),
                     torch.eye(3, len(master)).tolist(), torch.eye(3, len(auxiliary)).tolist())
    edge = next(e for e in edge_sets[0].edges if (
        e.master_start, e.auxiliary_start, e.master_length, e.auxiliary_length
    ) == (0, 0, len(master), len(auxiliary)))
    assert edge.matches[0].text == b"abc"
    assert len(edge.matches[0].master) == len(edge.matches[0].auxiliary) == 1


@pytest.mark.parametrize("reverse", [False, True])
def test_retokenization_scores_outside_top_k(reverse):
    long, split = tokenizer([" playing", "z"]), tokenizer([" play", "ing", "z"])
    a, b = [[1, 0], [0, 1]], [[0.2, 0, 0.8], [0, 0.3, 0.7]]
    config = SpanSearchConfig(top_k=1, band=0)
    if reverse:
        long, split, a, b = split, long, b, a
    result = find(long, split, a, b, config)[0]
    match = next(m for e in result.edges for m in e.matches if m.text == b" playing")
    assert exp((match.master if reverse else match.auxiliary)[0].log_probability) == pytest.approx(0.06)
    b[0][0] = 0.0
    assert not any(m.text == b" playing"
                   for e in find(long, split, a, b, config)[0].edges for m in e.matches)


def test_many_to_many_shift_and_region_boundaries():
    master = tokenizer([" play", "ing", " today", " z"])
    aux = tokenizer([" pla", "ying", " today", " z"])
    a = torch.eye(4).tolist()
    b = torch.eye(4)[[0, 1, 3, 2]].tolist()
    result = find(master, aux, a, b)[0]
    assert any(e.master_length == e.auxiliary_length == 2
               and e.matches[0].text == b" playing" for e in result.edges)
    assert any((e.master_start, e.auxiliary_start) == (2, 3) for e in result.edges)
    assert all(e.master_start == e.auxiliary_start
               for e in find(master, aux, a, b, SpanSearchConfig(band=0))[0].edges)
    regions = (MaskRegion(0, 0, 0, slice(0, 1)), MaskRegion(0, 2, 2, slice(1, 4)))
    assert all(m.text != b" playing" for result in find(master, aux, a, b, regions=regions)
               for e in result.edges for m in e.matches)
    singleton = (MaskRegion(0, 0, 0, slice(0, 1)),)
    assert not find(master, aux, a, b, regions=singleton)[0].edges


@pytest.mark.parametrize("left,right", [
    (" a", "a"), ("\ta", " a"), ("\r\n", "\n"), ("é", "e\u0301"),
    ("Play", "play"), ("x.", "x"), ("car", "automobile"), ("\ufffd", "\ufffd"),
    ("", ""), ("#", "#"),
])
def test_exact_byte_policy(left, right):
    assert not find(tokenizer([left]), tokenizer([right]), [[1]], [[1]])[0].edges


def test_contextual_decode_is_checked_on_each_use():
    class ContextTokenizer(ToyTokenizer):
        def decode(self, token_ids, **kwargs):
            if list(token_ids) == [1, 0]:
                return "z x"
            return super().decode(token_ids, **kwargs)

    regular = tokenizer(["x", "z"])
    context = ContextTokenizer(["x", "z", "#", "_"], mask_token="#", pad_token="_")
    assert find(regular, context, [[1, 0]], [[1, 0]])[0].edges
    assert not find(regular, context, [[1, 0]], [[1, 0]],
                    boundaries=(((1, None), (1, None)),))[0].edges


def test_byte_fragments_and_tokenizer_revision():
    class BytePieces(ToyTokenizer):
        def decode(self, token_ids, **kwargs):
            return bytes([0xC3, 0xA9][i] for i in token_ids).decode("utf-8", errors="replace")

        def __call__(self, text, **kwargs):
            return {"input_ids": [0, 1] if text == "é" else []}

    whole = tokenizer(["é"])
    fragments = BytePieces(["first", "second", "#", "_"], mask_token="#", pad_token="_")
    a, b = [[1], [0]], [[1, 0], [0, 1]]
    edge, = find(whole, fragments, a, b)[0].edges
    assert (edge.master_length, edge.auxiliary_length) == (1, 2)
    assert edge.matches[0].text == "é".encode()
    changed = tokenizer(["first", "second"])
    assert not find(whole, changed, a, b)[0].edges
    assert not find(whole, fragments, a[:1], b[:1])[0].edges


def test_aliases_keep_distinct_mass_once():
    class Aliases(ToyTokenizer):
        def decode(self, token_ids, **kwargs):
            return "".join("a" if i in (0, 1) else "" for i in token_ids)

    token = Aliases(["a", "alias", "#", "_"], mask_token="#", pad_token="_")
    edges = find(token, token, [[0.2, 0.8], [0.9, 0.1]], [[0.4, 0.6], [0.3, 0.7]])[0].edges
    edges = [e for e in edges if e.master_length == e.auxiliary_length == 1]
    assert {(e.master_start, e.auxiliary_start) for e in edges} == set(product(range(2), repeat=2))
    for e in edges:
        match, = e.matches
        assert [span.ids for span in match.master] == [(0,), (1,)]
        assert sum(exp(span.log_probability) for span in match.master) == pytest.approx(1)
        assert sum(exp(span.log_probability) for span in match.auxiliary) == pytest.approx(1)


def test_exhaustive_oracle_and_pruning():
    token = tokenizer(["a", "b"])
    config = SpanSearchConfig(beam=8, band=0)
    a = [[0.5, 0.5]] * 3
    edges = find(token, token, a, a, config)[0].edges
    expected = {(start, bytes(97 + i for i in ids))
                for start in range(3) for length in range(1, 4 - start)
                for ids in product(range(2), repeat=length)}
    observed = {(e.master_start, m.text) for e in edges for m in e.matches}
    assert observed == expected
    pruned = find(token, token, a, a, replace(config, beam=1))[0].edges
    actual = {(e.master_start, m.text) for e in pruned for m in e.matches}
    assert actual < expected
    assert len(actual) == 9
    assert any(m.text == b"aaa" for e in pruned for m in e.matches)


def test_length_limit_and_tiny_probabilities():
    whole, pieces = tokenizer(["abc", "z"]), tokenizer(["a", "b", "c", "z"])
    config = SpanSearchConfig(top_k=1, band=0)
    a = [[1, 0], [0, 1], [0, 1]]
    b = [[1e-150, 0, 0, 1], [0, 1e-150, 0, 1], [0, 0, 1e-150, 1]]
    result = find(whole, pieces, a, b, config)[0]
    match = next(m for e in result.edges for m in e.matches if m.text == b"abc")
    assert match.auxiliary[0].log_probability == pytest.approx(3 * log(1e-150))
    result = find(whole, pieces, a, b, replace(config, max_length=2))[0]
    assert result.length_rejections >= 1
    assert all(m.text != b"abc" for e in result.edges for m in e.matches)
