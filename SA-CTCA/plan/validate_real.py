"""Stage 06. Run from the repo root with PYTHONPATH=. python SA-CTCA/plan/validate_real.py --help."""

import argparse
import json
import math
import os
import resource
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import torch
from huggingface_hub import try_to_load_from_cache

from dllm.pipelines.tse import ctca_sampler, sampler, utils
from dllm.pipelines.tse.ctca.canvas import build_model_canvas_view
from dllm.pipelines.tse.ctca.native import validate_input
from dllm.pipelines.tse.loader import build_tse_sampler, load_tse_models
from dllm.pipelines.tse.models import TSEConfig
from dllm.utils.models import get_tokenizer

CHECKPOINTS = {
    "a": ("GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"),
    "b": ("Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"),
}
FIXTURES = (" playing", " Müller", " naïve", "한글", " déjà", "مرحبا", "    return x + 1\n", " café!")
PROMPTS = (
    "What is 19 plus 23? Give the answer.",
    "Complete the Python function:\ndef double(x):\n    ",
    "All robins are birds. A robin is in the yard. What follows?",
)


def pinned_paths():
    paths = {}
    for role, (name, revision) in CHECKPOINTS.items():
        path = try_to_load_from_cache(name, "config.json", revision=revision)
        if not isinstance(path, str):
            raise RuntimeError(f"Missing cached config for {name} at {revision}")
        paths[role] = str(Path(path).parent)
    return paths


def verify_tokenizers(tokenizers, config_limits):
    fixtures = []
    for text in FIXTURES:
        ids = {role: tok(text, add_special_tokens=False)["input_ids"] for role, tok in tokenizers.items()}
        for role, tok in tokenizers.items():
            other_role = "b" if role == "a" else "a"
            other = tokenizers[other_role]
            prompt = other.apply_chat_template(
                [{"role": "user", "content": "Return the answer."}],
                tokenize=True, add_generation_prompt=True,
            )
            view = build_model_canvas_view(
                prompt, [tok.mask_token_id, *ids[role], tok.mask_token_id],
                master_tokenizer=tok, model_tokenizer=other,
                master_mask_token_id=tok.mask_token_id, model_mask_token_id=other.mask_token_id,
                verify_runs=True, build_overlap=False,
            )
            assert view.generation_start == len(prompt)
            assert view.mask_pairs == ((0, 0), (len(ids[role]) + 1, len(ids[other_role]) + 1))
            assert view.input_ids.tolist() == [*prompt, other.mask_token_id, *ids[other_role], other.mask_token_id]
            decoded = other.decode(ids[other_role], clean_up_tokenization_spaces=False)
            assert decoded.encode("utf-8") == text.encode("utf-8")
        fixtures.append({"text": text, "utf8_hex": text.encode().hex(), "ids": ids})
    special = {}
    for role, tok in tokenizers.items():
        special[role] = {
            "length": len(tok), "mask": tok.mask_token_id, "pad": tok.pad_token_id,
            "eos": tok.eos_token_id, "special": tok.all_special_ids, "context": config_limits[role],
            "eos_bytes": tok.decode([tok.eos_token_id], skip_special_tokens=False).encode().hex(),
        }
    expansion = []
    for role, other_role, text in (("a", "b", " naïve"), ("b", "a", " Müller")):
        tokenizer, other = tokenizers[role], tokenizers[other_role]
        limit = config_limits[other_role]
        ids = next(f["ids"][role] for f in fixtures if f["text"] == text)
        generated = [tokenizer.mask_token_id, *ids, tokenizer.mask_token_id]
        view = build_model_canvas_view(
            [0] * (limit - len(generated)), generated, master_tokenizer=tokenizer,
            model_tokenizer=other, master_mask_token_id=tokenizer.mask_token_id,
            model_mask_token_id=other.mask_token_id, verify_runs=True, build_overlap=False,
        )
        assert len(view.input_ids) > limit
        # Test the same pre-forward guard using the actual checkpoint's position limit.
        config = SimpleNamespace(vocab_size=len(other), max_position_embeddings=limit)
        try:
            validate_input(view.input_ids.unsqueeze(0), SimpleNamespace(config=config), other)
        except ValueError as error:
            if "exceeds max_position_embeddings" not in str(error):
                raise
        else:
            raise AssertionError("An expanded auxiliary view exceeded its context limit")
        expansion.append({"master": role, "text": text, "auxiliary_length": len(view.input_ids), "limit": limit})
    return {"event": "tokenizers", "checkpoints": CHECKPOINTS, "fixtures": fixtures,
            "ids": special, "overflow_checks": expansion}


def _assert_trace(payload, auxiliary_weight):
    assert len(payload["commits"]) == len(payload["master_only_commits"]) == payload["scheduled"]
    active = set(payload["active_positions"])
    assert all(item["position"] in active for item in payload["commits"])
    eligible = matched_master = matched_aux = 0
    arities = Counter()
    shifts = Counter()
    for region in payload["regions"]:
        master_slots, auxiliary_slots = set(), set()
        cursor = (0, 0)
        for step in sorted([*region["matches"], *region["gaps"]], key=lambda move: sum(move["start"])):
            start_j, start_i = step["start"]
            stop_j, stop_i = step["end"]
            assert (start_j, start_i) == cursor
            cursor = (stop_j, stop_i)
            master = set(range(start_j, stop_j))
            auxiliary = set(range(start_i, stop_i))
            assert not (master_slots & master or auxiliary_slots & auxiliary)
            master_slots.update(master)
            auxiliary_slots.update(auxiliary)
            if "auxiliary_weight" in step:
                r, s = len(master), len(auxiliary)
                assert r > 0 and s > 0 and (start_j + region["master_start"]) in active
                arities[f"{r}:{s}"] += 1
                shifts[str(start_i - start_j)] += 1
                matched_master += r
                matched_aux += s
                zm, za = step["master_coverage"], step["auxiliary_coverage"]
                assert 0 <= zm <= 1 and 0 <= za <= 1
                expected = 0 if step["reason"] else auxiliary_weight * min(zm, za)
                assert math.isclose(step["auxiliary_weight"], expected, abs_tol=1e-8)
        length = len(master_slots)
        assert master_slots == auxiliary_slots == set(range(length))
        assert cursor == (length, length)
        assert set(range(region["master_start"], region["master_start"] + length)) <= active
        eligible += length
    assert eligible == len(active)
    payload.update(
        matched_master=matched_master, matched_auxiliary=matched_aux,
        master_gaps=eligible - matched_master, auxiliary_gaps=eligible - matched_aux,
        arities=dict(arities), shifts=dict(shifts),
    )


def sample_case(decoder, prompts, auxiliary_prompts, *, size, steps, block, alpha, debug):
    """Measure both on-device forward counts and commits from the real sample entry point."""
    paired = isinstance(decoder, ctca_sampler.CTCATSESampler)
    module = ctca_sampler if paired else sampler
    models = [decoder.master_model, decoder.auxiliary_model] if paired else [decoder.model_a]
    tokenizer = decoder.master_tokenizer if paired else decoder.tokenizer
    tokenizers = [tokenizer, decoder.auxiliary_tokenizer] if paired else [tokenizer]
    mask_id = tokenizer.mask_token_id
    weight = (1 - alpha if decoder.master_id == "a" else alpha) if paired else 0
    calls = [[] for _ in models]
    native_remaining = [[] for _ in models]
    raw_logits = [None] * len(models)
    commits, traces = [], []
    remaining = [size] * len(prompts)
    devices = {parameter.device for model in models
               if (parameter := next(model.parameters(), None)) is not None}
    devices = sorted(device.index for device in devices if device.type == "cuda")

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    def observe(model_index, args, kwargs):
        ids = args[0]
        attention = kwargs["attention_mask"]
        calls[model_index].append(list(ids.shape))
        if debug:
            masked = (ids == tokenizers[model_index].mask_token_id) & attention.bool()
            observed = masked.sum(dim=1).tolist()
            assert observed == remaining, (model_index, observed, remaining)
            native_remaining[model_index].append(observed)

    def observe_commit(canvas, positions, ids):
        updated = commit(canvas, positions, ids)
        if debug:
            values = positions.tolist()
            tokens = ids.tolist()
            assert len({tuple(pair) for pair in values}) == len(values)
            assert all(int(canvas[i, j]) == mask_id and token != mask_id
                       for (i, j), token in zip(values, tokens))
            for example, _ in values:
                remaining[example] -= 1
            observed = (canvas != updated).nonzero().tolist()
            assert sorted(observed) == sorted(values)
            commits.append([[i, j - len(prompts[i]), token] for (i, j), token in zip(values, tokens)])
        return updated

    def trace(event, payload):
        if event == "span_commit":
            _assert_trace(payload, weight)
            traces.append(payload)

    def check_fusion(rows, alignments, weight, **kwargs):
        fused, evidence = fusion(rows, alignments, weight, **kwargs)
        valid = torch.isfinite(fused).all() & (fused >= 0).all()
        assert bool(valid) and torch.allclose(fused.sum(dim=1), torch.ones_like(fused[:, 0]), atol=1e-6)
        matched = torch.zeros(len(fused), dtype=torch.bool, device=fused.device)
        for item in evidence:
            start = item.region.rows.start + item.edge.master_start
            if item.auxiliary_weight > 0:
                matched[start:start + item.edge.master_length] = True
        assert torch.equal(fused[~matched], rows.master[~matched])
        return fused, evidence

    def check_native(*args, **kwargs):
        native = forward_native(*args, **kwargs)
        assert not native.invalid_auxiliary_rows
        for index, (positions, probabilities, keyword) in enumerate((
            (native.master_positions, native.master, "temperature_master"),
            (native.auxiliary_positions, native.auxiliary, "temperature_auxiliary"),
        )):
            logits = raw_logits[index]
            batch, column = positions.to(logits.device).T
            if models[index].config.model_type.casefold() == "dream":
                column = (column - 1).clamp_min(0)
            expected = decoder._model_probabilities(
                logits[batch, column].to(probabilities.device),
                tokenizers[index], kwargs[keyword],
            )
            torch.testing.assert_close(probabilities, expected, atol=1e-6, rtol=1e-6)
            raw_logits[index] = None
        return native

    commit = module.commit_tokens
    fusion = ctca_sampler.fuse_spans
    options = dict(max_new_tokens=size, steps=steps, block_size=block, alpha=alpha)
    if paired:
        options["auxiliary_inputs"] = auxiliary_prompts
        if debug and decoder.alignment != "legacy":
            options["trace_callback"] = trace
    sync()
    for device in devices:
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with ExitStack() as stack:
        if debug:
            stack.enter_context(patch.object(module, "commit_tokens", observe_commit))
            stack.enter_context(patch.object(ctca_sampler, "fuse_spans", check_fusion))
        if debug and paired and decoder.alignment != "legacy":
            forward_native = decoder._forward_native_rows
            stack.enter_context(patch.object(decoder, "_forward_native_rows", check_native))
            for index, model in enumerate(models):
                hook = model.register_forward_hook(
                    lambda _, args, output, i=index: raw_logits.__setitem__(i, output.logits)
                )
                stack.callback(hook.remove)
        stack.enter_context(patch.object(utils, "_synchronize_cuda", sync))
        for index, model in enumerate(models):
            hook = model.register_forward_pre_hook(
                lambda _, args, kwargs, i=index: observe(i, args, kwargs), with_kwargs=True
            )
            stack.callback(hook.remove)
        output = decoder.sample(prompts, **options)
        sync()
    elapsed = time.perf_counter() - start
    generated = [row[len(prompt):len(prompt) + size].tolist() for row, prompt in zip(output, prompts)]
    assert all(len(ids) == size and mask_id not in ids for ids in generated)
    if paired:
        assert len(calls[0]) == len(calls[1])
    if debug:
        assert remaining == [0] * len(prompts) and len(commits) == len(calls[0])
        if traces:
            assert len(traces) == len(commits) * len(prompts)
            for index, observed in enumerate(commits):
                events = traces[index * len(prompts):(index + 1) * len(prompts)]
                expected = [[event["sample"], item["position"], item["token_id"]]
                            for event in events for item in event["commits"]]
                assert expected == observed
    decoded = []
    for ids in generated:
        end = next((i for i, token in enumerate(ids)
                    if token in {tokenizer.eos_token_id, getattr(tokenizer, "eot_token_id", None)}), len(ids))
        decoded.append(tokenizer.decode(ids[:end], clean_up_tokenization_spaces=False))
    return dict(
        generated=generated, text=decoded, commits=commits, traces=traces, native_calls=calls,
        native_remaining=native_remaining, wall_seconds=elapsed, tokens_per_second=size * len(prompts) / elapsed,
        gpu_peak_bytes={device: torch.cuda.max_memory_allocated(device) for device in devices},
        gpu_peak_reserved_bytes={device: torch.cuda.max_memory_reserved(device) for device in devices},
        host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def chat_prompts(tokenizer):
    return [tokenizer.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=True, add_generation_prompt=True,
    ) for question in PROMPTS]


def compare_samples(left, right):
    """Report the first commitment difference for the shared first example."""
    streams = [
        [[commit for commit in step if commit[0] == 0] for step in result["commits"]]
        for result in (left, right)
    ]
    difference = None
    for index in range(max(map(len, streams))):
        commits = [stream[index] if index < len(stream) else None for stream in streams]
        if commits[0] == commits[1]:
            continue
        difference = {"round": index + 1, "left_commits": commits[0], "right_commits": commits[1]}
        for name, result in (("left", left), ("right", right)):
            trace = [step for step in result["traces"] if step["sample"] == 0]
            if index < len(trace):
                step = trace[index]
                difference[f"{name}_scores"] = {
                    key: step[key] for key in ("active_positions", "master_scores", "fused_scores")
                    if key in step
                }
        break
    return {
        "exact_output_match": left["generated"][0] == right["generated"][0],
        "exact_commit_match": difference is None,
        "first_commit_difference": difference,
    }


def profile_pair(run, prompts, auxiliary, size, steps, repeats, modes=("legacy", "c4")):
    """Warm up each arm at this size and alternate their timed runs."""
    timed = {mode: [] for mode in modes}
    warmed = {
        mode for mode in modes
        if run(mode, "profile_warmup", prompts, auxiliary, size, steps, debug=False) is not None
    }
    for repeat in range(repeats):
        order = modes if repeat % 2 == 0 else modes[::-1]
        for mode in order:
            if mode in warmed:
                result = run(mode, "profile", prompts, auxiliary, size, steps,
                             debug=False, repeat=repeat + 1)
                if result is not None:
                    timed[mode].append(result)

    summary = {}
    for mode, samples in timed.items():
        if not samples:
            continue
        summary[mode] = {
            "successful_repeats": len(samples),
            "forward_round_counts": [len(item["native_calls"][0]) for item in samples],
            "median_wall_seconds": median(item["wall_seconds"] for item in samples),
            "median_tokens_per_second": median(item["tokens_per_second"] for item in samples),
            "peak_allocated_bytes": {
                device: max(item["gpu_peak_bytes"][device] for item in samples)
                for device in samples[0]["gpu_peak_bytes"]
            },
            "peak_reserved_bytes": {
                device: max(item["gpu_peak_reserved_bytes"][device] for item in samples)
                for device in samples[0]["gpu_peak_reserved_bytes"]
            },
        }
    rounds = {count for mode in summary.values() for count in mode["forward_round_counts"]}
    complete = all(len(samples) == repeats for samples in timed.values())
    matched = complete and rounds == {steps}
    reference, variant = modes
    ratio = (summary[variant]["median_wall_seconds"] / summary[reference]["median_wall_seconds"]
             if matched else None)
    result = {
        "size": size, "requested_steps": steps, "requested_repeats": repeats,
        "complete": complete, "matched_forward_rounds": matched, "modes": summary,
    }
    if modes == ("legacy", "c4"):
        result["c4_to_c0_wall_ratio"] = ratio
    else:
        result.update(reference=reference, variant=variant, variant_to_reference_wall_ratio=ratio)
    return result


def first_round_search(result):
    """Summarize alignment on the initial canvas shared by both top-k arms."""
    step = result["traces"][0]
    matches = [match for region in step["regions"] for match in region["matches"]]
    return {
        "active_positions": len(step["active_positions"]),
        "candidate_edges": sum(region["candidate_edges"] for region in step["regions"]),
        "matched_master": step["matched_master"],
        "matched_auxiliary": step["matched_auxiliary"],
        "arities": step["arities"],
        "mean_effective_weight_per_master_slot": sum(
            match["auxiliary_weight"] * (match["end"][0] - match["start"][0]) for match in matches
        ) / len(step["active_positions"]),
    }


def run_gpu(paths, args, write):
    if torch.cuda.device_count() < 2:
        raise RuntimeError("Stage 06 needs an allocation with two CUDA GPUs")
    torch.manual_seed(607)
    write({"event": "hardware", "torch": torch.__version__, "cuda": torch.version.cuda,
           "devices": [torch.cuda.get_device_name(i) for i in (0, 1)],
           "device_total_bytes": [torch.cuda.get_device_properties(i).total_memory for i in (0, 1)],
           "seed": 607})
    config = TSEConfig(paths["a"], paths["b"], ctca_enabled=True, ctca_alignment="c4", dtype=args.dtype)
    started = time.perf_counter()
    models = load_tse_models(config)
    write({"event": "model_load", "wall_seconds": time.perf_counter() - started, "config": asdict(config)})
    failures = []
    variant = f"c4_top{args.compare_top_k}" if args.compare_top_k else None
    modes = (("c4", variant) if variant else ("c4",) if args.batch_check_only
             else ("legacy", "c4"))
    for role in ((args.batch_check_only,) if args.batch_check_only else ("a", "b")):
        other = "b" if role == "a" else "a"
        pair = {}
        prompts = chat_prompts(models.tokenizer_for(role))
        auxiliary = chat_prompts(models.tokenizer_for(other))
        write({"event": "prompts", "master": role, "texts": PROMPTS, "master_ids": prompts, "auxiliary_ids": auxiliary})
        for mode in modes:
            try:
                current = replace(
                    config, master_model=role,
                    ctca_alignment="c4" if mode == variant else mode,
                    ctca_span_search=replace(config.ctca_span_search, top_k=args.compare_top_k)
                    if mode == variant else config.ctca_span_search,
                )
                start = time.perf_counter()
                pair[mode] = build_tse_sampler(current, models)
                for device in (0, 1):
                    torch.cuda.synchronize(device)
                write({"event": "sampler_init", "master": role, "mode": mode,
                       "span_top_k": current.ctca_span_search.top_k if mode != "legacy" else None,
                       "wall_seconds": time.perf_counter() - start})
            except Exception as error:
                failures.append((role, mode, str(error)))
                write({"event": "error", "master": role, "mode": mode, "error": repr(error)})

        def run(mode, case, master_prompts, auxiliary_prompts, size, steps,
                alpha=.5, debug=True, repeat=None):
            if mode not in pair:
                return None
            try:
                result = sample_case(pair[mode], master_prompts, auxiliary_prompts, size=size,
                                     steps=steps, block=size, alpha=alpha, debug=debug)
                write({"event": "sample", "master": role, "mode": mode, "case": case,
                       "size": size, "steps": steps, "alpha": alpha, "debug": debug,
                       "repeat": repeat, **result})
                return result
            except Exception as error:
                failures.append((role, mode, case, str(error)))
                write({"event": "error", "master": role, "mode": mode, "case": case,
                       "size": size, "steps": steps, "repeat": repeat, "error": repr(error)})
                return None

        if args.profile_only or variant:
            for size in args.sizes:
                timers = {"TSE_TIMERS": "0"} if variant else {}
                with patch.dict(os.environ, timers):
                    summary = profile_pair(
                        run, prompts[:1], auxiliary[:1], size,
                        args.profile_steps, args.profile_repeats, modes=modes,
                    )
                record = {"event": "profile_summary", "master": role, **summary}
                write(record)
                print(json.dumps(record), flush=True)
                if not summary["matched_forward_rounds"]:
                    failures.append((role, size, "incomplete profile or differing forward budgets"))
                if variant and summary["complete"]:
                    with patch.dict(os.environ, {"TSE_TIMERS": "1"}):
                        traces = {}
                        for mode in modes:
                            print(f"[search-trace] master={role} slots={size} mode={mode}", flush=True)
                            traces[mode] = run(
                                mode, "search_trace", prompts[:1], auxiliary[:1],
                                size, args.profile_steps,
                            )
                    if all(result is not None for result in traces.values()):
                        record = {
                            "event": "search_comparison", "master": role, "size": size,
                            "reference": "c4", "variant": variant,
                            "first_round": {mode: first_round_search(result)
                                            for mode, result in traces.items()},
                            **compare_samples(traces["c4"], traces[variant]),
                        }
                        write(record)
                        print(json.dumps(record), flush=True)
            continue

        if args.batch_check_only:
            single = run("c4", "single", prompts[:1], auxiliary[:1], 8, 4)
            batched = run("c4", "all_tasks", prompts, auxiliary, 8, 4)
            same_length = run("c4", "same_length_batch", prompts[:1] * len(prompts),
                              auxiliary[:1] * len(auxiliary), 8, 4)
            if single is not None:
                for case, result in (("batch", batched), ("same_length_batch", same_length)):
                    if result is None:
                        continue
                    comparison = compare_samples(single, result)
                    record = {"event": "comparison", "master": role, "case": case, **comparison}
                    write(record)
                    print(json.dumps(record), flush=True)
            continue

        tok = models.tokenizer_for(role)
        pair["standalone"] = sampler.TSESampler(
            models.model_for(role), None, tok, getattr(config, f"model_{role}_device"),
        )
        single = run("c4", "single", prompts[:1], auxiliary[:1], 8, 4)
        replay = run("c4", "repeat", prompts[:1], auxiliary[:1], 8, 4)
        batched = run("c4", "all_tasks", prompts, auxiliary, 8, 4)
        standalone = run("standalone", "zero_weight_control", prompts[:1], None, 8, 4)
        endpoint = run("c4", "zero_weight", prompts[:1], auxiliary[:1], 8, 4, 1 if role == "a" else 0)
        legacy = run("legacy", "single", prompts[:1], auxiliary[:1], 8, 4)
        legacy_replay = run("legacy", "repeat", prompts[:1], auxiliary[:1], 8, 4)
        for label, left, right in (
            ("repeat", single, replay), ("batch", single, batched),
            ("zero_weight", standalone, endpoint), ("legacy_repeat", legacy, legacy_replay),
        ):
            if left is None or right is None:
                continue
            comparison = compare_samples(left, right)
            write({"event": "comparison", "master": role, "case": label, **comparison})
            if not (comparison["exact_output_match"] and comparison["exact_commit_match"]):
                failures.append((role, label, "decoding trace mismatch"))
        for mode in ("legacy", "c4"):
            run(mode, "warmup", prompts[:1], auxiliary[:1], 8, 4, debug=False)
            for size in args.sizes:
                run(mode, "profile", prompts[:1], auxiliary[:1], size, args.profile_steps, debug=False)
    if failures:
        raise RuntimeError(f"{len(failures)} cases failed. See the JSONL result file.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizers-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--profile-steps", type=int, default=4)
    parser.add_argument("--profile-only", action="store_true",
                        help="Run matched C0/C4 resource profiles for both masters.")
    parser.add_argument("--profile-repeats", type=int, default=2)
    parser.add_argument("--compare-top-k", type=int, metavar="K",
                        help="Compare C4 top-K against the default top-32 for both masters.")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--batch-check-only", choices=("a", "b"),
                        help="Record C4 batch differences for one master without enforcing exact parity.")
    args = parser.parse_args()
    if args.sizes is None:
        args.sizes = [256, 768] if args.compare_top_k is not None else (
            [256, 512, 768] if args.profile_only else [8]
        )
    if args.profile_steps < 1 or min(args.sizes) < 1 or args.profile_repeats < 1:
        parser.error("Profile sizes, steps and repeats must be positive")
    modes = (args.profile_only, args.compare_top_k is not None,
             args.batch_check_only is not None, args.tokenizers_only)
    if sum(modes) > 1:
        parser.error("Choose only one of the profile, top-k comparison, batch or tokenizer modes.")
    if args.compare_top_k is not None and not 1 <= args.compare_top_k < 32:
        parser.error("--compare-top-k must be between 1 and 31.")
    if (args.profile_only or args.compare_top_k) and args.profile_steps > min(args.sizes):
        parser.error("Profile steps cannot exceed the smallest canvas size.")
    if args.dtype == "float32" and not (args.batch_check_only or args.tokenizers_only):
        parser.error("Use float32 with the short batch diagnostic.")
    if args.dtype == "float32":
        torch.set_float32_matmul_precision("highest")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    paths = pinned_paths()
    tokenizers = {role: get_tokenizer(model_name_or_path=path) for role, path in paths.items()}
    configs = {role: json.loads((Path(path) / "config.json").read_text()) for role, path in paths.items()}
    limits = {role: cfg.get("max_position_embeddings") or cfg.get("max_sequence_length")
              for role, cfg in configs.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as result:
        def write(record):
            print(json.dumps(record, ensure_ascii=False), file=result, flush=True)

        write({"event": "run", "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(), "paths": paths, "sizes": args.sizes, "profile_steps": args.profile_steps,
               "phase_timers": os.environ.get("TSE_TIMERS", ""), "batch_check_only": args.batch_check_only,
               "dtype": args.dtype, "profile_only": args.profile_only, "profile_repeats": args.profile_repeats,
               "compare_top_k": args.compare_top_k,
               "worktree": subprocess.check_output(["git", "status", "--short"], text=True).splitlines()})
        write(verify_tokenizers(tokenizers, limits))
        if not args.tokenizers_only:
            run_gpu(paths, args, write)


if __name__ == "__main__":
    main()
