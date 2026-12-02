"""Run with python -m pytest /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_union_sampler.py."""

from types import SimpleNamespace

import pytest
import torch

from dllm.pipelines.tse import ctca_union_sampler as union
from dllm.pipelines.tse.loader import TSEModels, build_tse_sampler
from dllm.pipelines.tse.models import TSEConfig


class ToyTokenizer:
    mask_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    all_special_ids = [0, 1, 2]

    def __init__(self, pieces):
        self.ids = {piece: index for index, piece in enumerate(pieces, 3)}
        self.pieces = {index: piece for piece, index in self.ids.items()}
        self.ordered = sorted(self.ids, key=len, reverse=True)

    def get_vocab(self):
        return {"<mask>": 0, "<pad>": 1, "<end>": 2, **self.ids}

    def decode(self, ids, **kwargs):
        return "".join(self.pieces.get(token, "") for token in ids)

    def __call__(self, text, **kwargs):
        ids = []
        while text:
            piece = next(
                (piece for piece in self.ordered if text.startswith(piece)), None
            )
            if piece is None:
                return {"input_ids": []}
            ids.append(self.ids[piece])
            text = text[len(piece) :]
        return {"input_ids": ids}


class ToyModel(torch.nn.Module):
    def __init__(self, tokenizer, initial, later):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = SimpleNamespace(vocab_size=len(tokenizer.get_vocab()))
        self.initial = initial
        self.later = later
        self.forwards = []

    def forward(self, input_ids, attention_mask):
        initial = not self.forwards
        self.forwards.append(input_ids.tolist())
        logits = torch.full((*input_ids.shape, self.config.vocab_size), -25.0)
        for row, values in enumerate(input_ids.tolist()):
            masks = [
                index
                for index, token in enumerate(values)
                if token == self.tokenizer.mask_token_id
            ]
            for rank, position in enumerate(masks):
                scores = self.initial[rank] if initial else self.later
                for piece, logit in scores.items():
                    logits[row, position, self.tokenizer.ids[piece]] = logit
        return SimpleNamespace(logits=logits)


def make_pair(reverse=False):
    dream = ToyTokenizer(["count", "er", " is"])
    llada = ToyTokenizer(["counter", "count", "er", " is"])
    model_a = ToyModel(dream, [{"count": 8}, {"er": 6, " is": 5}], {" is": 8})
    model_b = ToyModel(llada, [{"counter": 8}, {" is": 8}], {" is": 8})
    if reverse:
        dream, llada, model_a, model_b = llada, dream, model_b, model_a
    config = TSEConfig(
        "test/a",
        "test/b",
        model_a_device="cpu",
        model_b_device="cpu",
        ctca_enabled=True,
        ctca_commitment_mode="union",
        master_model="b",
    )
    sampler = build_tse_sampler(config, TSEModels(model_a, model_b, dream, llada))
    return sampler, (model_a, model_b)


@pytest.mark.parametrize("reverse", [False, True])
def test_union_uses_one_forward_per_model_and_respects_mixed_quotas(
    monkeypatch, reverse
):
    sampler, models = make_pair(reverse)
    monkeypatch.setattr(
        union,
        "get_num_transfer_tokens",
        lambda *args, **kwargs: torch.tensor([[1, 1], [2, 0]]),
    )
    history = []
    select = sampler._select

    def record(canvas, prompts, scores, count, alpha):
        output = select(canvas, prompts, scores, count, alpha)
        assert canvas.count(None) - output.count(None) == count
        history.append(output)
        return output

    monkeypatch.setattr(sampler, "_select", record)
    results = sampler.sample(
        [[], []],
        auxiliary_inputs=[[], []],
        max_new_tokens=2,
        steps=2,
        block_size=2,
    )

    assert history == [["counter", None], ["count", " is"], ["counter", " is"]]
    assert results == ["counter is", "count is"]
    assert [len(model.forwards) for model in models] == [2, 2]
    dream, llada = (models[1], models[0]) if reverse else models
    assert dream.forwards[-1] == [
        [dream.tokenizer.ids["count"], dream.tokenizer.ids["er"], 0]
    ]
    assert llada.forwards[-1] == [[llada.tokenizer.ids["counter"], 0]]


def prediction_rows(vocab, piece_rows):
    return {
        slot: {vocab.tokenizer.ids[piece]: probability for piece, probability in row}
        for slot, row in piece_rows.items()
    }


@pytest.mark.parametrize("rows_to_keep", [{0, 1, 2}, {0, 1}, {0, 2}, {0}])
def test_second_and_third_piece_must_be_in_consecutive_top_rows(rows_to_keep):
    dream = union._Vocabulary(ToyTokenizer(["count", "er", "s"]), 6, "cpu", True)
    llada = union._Vocabulary(ToyTokenizer(["counters", "count"]), 5, "cpu", True)
    rows = (
        prediction_rows(
            dream,
            {
                slot: [(piece, 0.9)]
                for slot, piece in enumerate(["count", "er", "s"])
                if slot in rows_to_keep
            },
        ),
        prediction_rows(llada, {0: [("counters", 0.9)]}),
    )
    routes = union._slot_routes((dream, llada), rows, 0)
    if rows_to_keep == {0, 1, 2}:
        assert any(route.text == "counters" and route.width == 3 for route in routes)
    else:
        assert all(route.text != "counters" for route in routes)
        assert any(
            route.text == "count" and route.blocked_by is None for route in routes
        )


def test_short_proposals_can_match_many_to_many():
    dream = union._Vocabulary(
        ToyTokenizer(["un", "helpful", "ful", "help"]), 7, "cpu", True
    )
    llada = union._Vocabulary(
        ToyTokenizer(["unhelp", "ful", "un", "help"]), 7, "cpu", True
    )
    rows = (
        prediction_rows(dream, {0: [("un", 0.9)], 1: [("helpful", 0.9)]}),
        prediction_rows(llada, {0: [("unhelp", 0.9)], 1: [("ful", 0.9)]}),
    )
    routes = union._slot_routes((dream, llada), rows, 0)
    assert any(route.text == "unhelpful" and route.width == 2 for route in routes)


def test_proposal_cap_across_widths_and_spaces_are_exact():
    pieces = [f" word-{index:02d}" for index in range(40)]
    vocab = union._Vocabulary(
        ToyTokenizer([*pieces, "ing"]), len(pieces) + 4, "cpu", True
    )
    rows = prediction_rows(
        vocab,
        {
            0: [(piece, 1 / (index + 2)) for index, piece in enumerate(pieces[:32])],
            1: [("ing", 0.9)],
        },
    )
    proposals = list(union._proposals(vocab, rows, 0))
    assert len(proposals) == len({text for text, _ in proposals}) == 32
    assert {len(ids) for _, ids in proposals} == {1, 2}
    assert all(text.startswith(" ") for text, _ in proposals)


def test_fusion_can_choose_text_that_is_neither_models_top_choice():
    tokenizer = ToyTokenizer(["red", "blue", "green"])
    models = tuple(ToyModel(tokenizer, [], {}) for _ in range(2))
    sampler = union.CTCAUnionSampler(
        models, (tokenizer, tokenizer), ("cpu", "cpu"), master_id="a"
    )
    scores = {
        0: [
            ((0.54, 0.01), "red", 1, None),
            ((0.01, 0.54), "blue", 1, None),
            ((0.45, 0.45), "green", 1, None),
        ]
    }
    assert sampler._select([None], ([], []), scores, 1, 0.5) == ["green"]


def test_native_context_limit_activates_prefix_fallback():
    sampler, models = make_pair()
    models[0].config.max_position_embeddings = 2
    models[1].config.max_sequence_length = 2
    sampler = union.CTCAUnionSampler(
        models,
        tuple(model.tokenizer for model in models),
        ("cpu", "cpu"),
        master_id="a",
    )
    scores = {
        0: [((0.9, 0.9), "counter", 2, None), ((0.8, 0.8), "count", 1, ("counter", 2))],
        1: [((0.5, 0.5), " is", 1, None)],
    }
    assert sampler._select([None, None], ([], []), scores, 1, 0.5) == ["count", None]
