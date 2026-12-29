"""From the repository root, run PYTHONPATH=.:scripts/tests python SA-CTCA/plan/replay.py."""

import json
from pathlib import Path
from unittest.mock import patch

import torch
from test_ctca import ToyTokenizer
from test_ctca_sampler import FixedMaskedModel

from dllm.pipelines.tse import ctca_sampler, sampler


def capture(master, standalone):
    tokens = {
        "a": ToyTokenizer(["a", "b", "c", "ab", "_", "#"], mask_token="#", pad_token="_"),
        "b": ToyTokenizer(["a", "b", "c", "-", "?"], mask_token="?", pad_token="-"),
    }
    prompts = {"a": [[3], [0, 1, 2]], "b": [[0, 1], [0, 1, 2]]}
    auxiliary = "b" if master == "a" else "a"
    models = {
        "a": FixedMaskedModel(6, preferred_token_id=3),
        "b": FixedMaskedModel(5, preferred_token_id=0),
    }
    models["a"].config.model_type = "llada"
    models["b"].config.model_type = "Dream"
    calls = {"a": [], "b": []}
    for role, model in models.items():
        model.register_forward_pre_hook(
            lambda module, args, key=role: calls[key].append(args[0].tolist())
        )

    options = dict(max_new_tokens=4, steps=4, block_size=2)
    if standalone:
        module = sampler
        decoder = sampler.TSESampler(models[master], None, tokens[master], "cpu")
    else:
        module = ctca_sampler
        decoder = ctca_sampler.CTCATSESampler(
            models[master], models[auxiliary], tokens[master], tokens[auxiliary],
            "cpu", "cpu", master_id=master, auxiliary_id=auxiliary,
            min_anchors=3, cache_dir=None, projection_top_k=3,
        )
        options.update(auxiliary_inputs=prompts[auxiliary], selection_mode="tse", alpha=0.5,
                       temperature_b=2.0)
    if standalone and master == "b":
        options["temperature_a"] = 2.0

    rounds = []
    schedules = []
    transfer = module.get_num_transfer_tokens
    select = module.select_positions
    commit = module.commit_tokens

    def record_schedule(*args, **kwargs):
        matrix = transfer(*args, **kwargs)
        schedules.append(matrix.tolist())
        return matrix

    def record_selection(scores, predicted, active, counts):
        positions, ids = select(scores, predicted, active, counts)
        rounds.append(dict(active=active.tolist(), positions=positions.tolist(), ids=ids.tolist()))
        return positions, ids

    def record_commit(*args):
        canvas = commit(*args)
        rounds[-1]["canvas"] = canvas.tolist()
        return canvas

    with (
        patch.object(module, "get_num_transfer_tokens", record_schedule),
        patch.object(module, "select_positions", record_selection),
        patch.object(module, "commit_tokens", record_commit),
    ):
        output = decoder.sample(prompts[master], **options)
    assert len(calls[master]) == len(rounds) == 4
    assert len(calls[auxiliary]) == (0 if standalone else 4)
    assert schedules == [[[1, 1], [1, 1]]] * 2
    if master == "a" and not standalone:
        expanded = calls["b"][1][0][2:]
        assert expanded.count(4) == 3 and expanded.count(1) == 1, expanded
    return dict(
        prompts=prompts[master], schedules=schedules, rounds=rounds,
        inputs=calls, counts={role: len(rows) for role, rows in calls.items()},
        output=[tokens[master].decode(row[len(prompt):len(prompt) + 4])
                for row, prompt in zip(output, prompts[master])],
    )


def main():
    torch.manual_seed(0)
    reference = Path(__file__).with_name("reference.json")
    expected = json.loads(reference.read_text())
    for role in ("a", "b"):
        for mode in ("standalone", "c0"):
            key = f"{mode}_{role}"
            observed = capture(role, mode == "standalone")
            assert observed == expected[key], (key, observed)
            print(key, observed["counts"], observed["output"])


if __name__ == "__main__":
    main()
