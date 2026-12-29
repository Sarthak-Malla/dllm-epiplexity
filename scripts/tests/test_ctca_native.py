"""Run python -m pytest scripts/tests/test_ctca_native.py for SA-CTCA stage 01."""

from dataclasses import replace

import pytest
import torch

from dllm.pipelines.tse.ctca.canvas import build_model_canvas_view
from dllm.pipelines.tse.ctca.native import (
    MaskRegion,
    SpanSearchConfig,
    paired_positions,
    position_candidates,
    validate_schedule,
)
from dllm.pipelines.tse.ctca_sampler import CTCATSESampler
from test_ctca import ToyTokenizer
from test_ctca_sampler import FixedMaskedModel


class SentinelModel(FixedMaskedModel):
    calls = 0
    bad_row = None

    def forward(self, input_ids, attention_mask=None):
        self.calls += 1
        output = super().forward(input_ids, attention_mask)
        logits = output.logits.zero_()
        for sample in range(len(input_ids)):
            for col in range(input_ids.shape[1]):
                logits[sample, col, (col + sample) % 3] = 4
        if self.bad_row is not None:
            logits[0, self.bad_row, 0] = torch.nan
        return output


@pytest.fixture
def decoder():
    master = ToyTokenizer(["a", "b", "c", "ab", "_", "#"], mask_token="#", pad_token="_")
    aux = ToyTokenizer(["a", "b", "c", "-", "?"], mask_token="?", pad_token="-")
    dream = SentinelModel(6)  # One unused output ID
    dream.config.model_type = "Dream"
    return CTCATSESampler(
        SentinelModel(6), dream, master, aux, "cpu", "cpu",
        master_id="a", auxiliary_id="b", min_anchors=3, cache_dir=None,
    )


def gather(decoder, block=range(4), **kwargs):
    canvas = torch.tensor([[1, 5, 3, 5, 5, 4], [1, 2, 5, 5, 5, 5]])
    return decoder._forward_native_rows(
        canvas, (canvas != 4).long(), [1, 2], [torch.zeros(5, dtype=torch.long), torch.tensor([2])],
        4, block=block, **kwargs,
    )


def test_native_positions_and_regions(decoder):
    rows = gather(decoder, range(3))
    assert rows.master_positions.tolist() == [[0, 1], [0, 3], [1, 2], [1, 3], [1, 4]]
    assert rows.auxiliary_positions.tolist() == [[0, 5], [0, 8], [1, 1], [1, 2], [1, 3]]
    assert rows.regions == (
        MaskRegion(0, 0, 0, slice(0, 1)),
        MaskRegion(0, 2, 3, slice(1, 2)),
        MaskRegion(1, 0, 0, slice(2, 5)),
    )
    assert rows.boundaries == (((1, 3), (0, 0)), ((3, None), (1, None)), ((2, None), (2, None)))
    assert rows.master.argmax(1).tolist() == [1, 0, 0, 1, 2]
    assert rows.auxiliary.argmax(1).tolist() == [1, 1, 1, 2, 0]
    assert decoder.master_model.calls == decoder.auxiliary_model.calls == 1
    for probs in (rows.master, rows.auxiliary):
        torch.testing.assert_close(probs.sum(1), torch.ones(5))
    assert not rows.master[:, 5].any()
    assert not rows.auxiliary[:, 4:].any()
    assert not rows.invalid_auxiliary_rows
    assert gather(decoder, range(3, 4)).master_positions.tolist() == [[0, 4], [1, 5]]


def test_position_top32_and_ties():
    rows = torch.arange(1, 81, dtype=torch.float32).reshape(2, 40)
    rows[1] = 1
    rows /= rows.sum(1, keepdim=True)
    original = rows.clone()
    seeds = position_candidates(rows, [39], SpanSearchConfig().top_k)
    assert seeds.token_ids.tolist() == [list(range(38, 6, -1)), list(range(32))]
    assert torch.equal(seeds.probabilities, rows.gather(1, seeds.token_ids))
    assert (seeds.probabilities.sum(1) < 1).all()
    assert torch.equal(rows, original)


def test_full_lookup_beyond_seeds(decoder):
    rows = gather(decoder, search=SpanSearchConfig(top_k=1))
    assert rows.master_candidates.token_ids.shape == (7, 1)
    assert rows.auxiliary_candidates.token_ids.shape == (7, 1)
    assert 0 < rows.auxiliary[0, 2] < rows.auxiliary_candidates.probabilities[0, 0] < 1


def test_auxiliary_failure_is_local(decoder):
    decoder.auxiliary_model.bad_row = 4
    rows = gather(decoder)
    assert rows.invalid_auxiliary_rows == (0,)
    assert (rows.auxiliary_candidates.token_ids[0] == -1).all()
    torch.testing.assert_close(rows.auxiliary[1:].sum(1), torch.ones(6))
    decoder.master_model.bad_row = 1
    with pytest.raises(ValueError, match="finite"):
        gather(decoder)


def test_rebuild_and_contraction(decoder):
    cache = {}

    def rebuild(ids, run_cache):
        return build_model_canvas_view(
            [0], ids, master_tokenizer=decoder.auxiliary_tokenizer,
            model_tokenizer=decoder.master_tokenizer, master_mask_token_id=4,
            model_mask_token_id=5, run_cache=run_cache, verify_runs=True,
        )

    assert rebuild([0, 4, 1, 4], cache).mask_pairs == ((1, 1), (3, 3))
    for store in (cache, cache, None):
        view = rebuild([0, 1, 1, 4], store)
        assert view.input_ids.tolist() == [0, 3, 1, 5]
        assert view.mask_pairs == ((3, 2),)
    with pytest.raises(ValueError, match="correspondence"):
        paired_positions([replace(view, mask_pairs=())], [1], torch.tensor([[0, 0, 0, 0, 1]]), 5, range(4))


def test_literal_mask_rejected(decoder):
    literal = ToyTokenizer(["?", "!", "#"], mask_token="#", pad_token="!")
    with pytest.raises(ValueError, match="lossless"):
        build_model_canvas_view(
            [], [0], master_tokenizer=literal, model_tokenizer=decoder.auxiliary_tokenizer,
            master_mask_token_id=2, model_mask_token_id=4, verify_runs=True,
        )


def test_limits_and_temperatures(decoder):
    for invalid in (float("nan"), float("inf"), 0):
        with pytest.raises(ValueError, match="temperatures"):
            gather(decoder, temperature_master=invalid)
    decoder.auxiliary_model.config.max_position_embeddings = 9
    with pytest.raises(ValueError, match="exceeds"):
        gather(decoder)
    assert decoder.master_model.calls == decoder.auxiliary_model.calls == 0


@pytest.mark.parametrize("settings", [
    dict(top_k=0), dict(max_length=0), dict(beam=-1), dict(band=-1),
    dict(shift_penalty=float("inf")), dict(master_gap=-1), dict(threshold=float("nan")),
])
def test_search_validation(settings):
    with pytest.raises(ValueError):
        SpanSearchConfig(**settings)


def test_schedule():
    validate_schedule(torch.tensor([[2, 2, 1], [0, 1, 1]]), torch.tensor([5, 2]))
    # A compacted single round is legal unless the experiment fixes two rounds.
    validate_schedule(torch.tensor([[2]]), torch.tensor([2]))
    for counts in ([[3, -1]], [[0.5, 1.5]], [[2]], [[2, 1]]):
        with pytest.raises(ValueError):
            validate_schedule(torch.tensor(counts), torch.tensor([2]), expected_rounds=2)


def test_invalid_native_ids(decoder):
    decoder.auxiliary_tokenizer.eos_token_id = 100
    with pytest.raises(ValueError, match="eos_token_id"):
        gather(decoder)


def test_native_temperature_and_support(decoder):
    logits = torch.tensor([[0.0, 3.0, 0.0, 0.0, 100.0, 100.0]])
    probs = decoder._model_probabilities(logits, decoder.auxiliary_tokenizer, 2.0)
    torch.testing.assert_close(probs[:, :4], (logits[:, :4] / 2).softmax(-1))
    assert not probs[:, 4:].any()
    with pytest.raises(ValueError, match="finite"):
        decoder._model_probabilities(logits.fill_(float("-inf")), decoder.master_tokenizer, 1.0)
