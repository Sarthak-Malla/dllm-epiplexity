"""Run the GSM8K benchmark or prompt pilot with python -m dllm.pipelines.tie.eval --help."""

import argparse
import json
import os
import statistics
import sys
from collections import defaultdict
from dataclasses import asdict, replace
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from lm_eval import evaluator
from lm_eval.api.model import LM

from .adapter import CHECKPOINTS, load_adapter
from .gsm8k import PROMPT, TASK_NAME, make_task
from .sampler import TIESampler, TIESamplerConfig

PAPER_ACCURACY = {"llada": 78.77, "dream": 78.39, "post": 80.29, "tie": 83.47}


def _check_cuda_devices(devices):
    requested = [
        device for device in dict.fromkeys(devices) if torch.device(device).type == "cuda"
    ]
    if not requested:
        return
    visibility = " ".join(
        f"{name}={os.environ.get(name, '<unset>')}"
        for name in ("SLURMD_NODENAME", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")
    )
    print(f"CUDA placement for {', '.join(requested)}: {visibility}", flush=True)
    for device in requested:
        try:
            properties = torch.cuda.get_device_properties(device)
        except (RuntimeError, AssertionError, torch.cuda.DeferredCudaCallError) as error:
            detail = str(error).split("\n", 1)[0]
            raise ValueError(
                f"Cannot initialize requested device {device}. {detail}"
            ) from error
        print(f"{device}: {properties.name}", flush=True)


class TIEEvalHarness(LM):
    def __init__(self, sampler):
        super().__init__()
        self.sampler = sampler
        self.traces = {}

    def loglikelihood(self, requests):
        raise NotImplementedError("TIE GSM8K uses generate_until")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError("TIE GSM8K uses generate_until")

    def generate_until(self, requests):
        answers = []
        total = len(requests)
        print(f"Generating answers for {total} questions", file=sys.stderr, flush=True)
        generation_start = perf_counter()
        for completed, request in enumerate(requests, start=1):
            prompt, options = request.args
            start = perf_counter()
            result = self.sampler.generate(prompt)
            elapsed = perf_counter() - start
            answer = result.selected.answer
            end = min(
                (answer.index(stop) for stop in options.get("until", []) if stop in answer),
                default=len(answer),
            )
            answers.append(answer[:end])
            self.traces[request.doc_id] = {**asdict(result), "wall_seconds": elapsed}
            mean_seconds = (perf_counter() - generation_start) / completed
            remaining = timedelta(seconds=round(mean_seconds * (total - completed)))
            print(
                f"Generated {completed}/{total} questions | last {elapsed:.1f}s | "
                f"mean {mean_seconds:.1f}s/question | ETA {remaining}",
                file=sys.stderr,
                flush=True,
            )
        return answers


def evaluate(sampler, task, *, limit=None, indices=None):
    harness = TIEEvalHarness(sampler)
    if indices is not None:
        if not indices:
            raise ValueError("A test shard must contain at least one example")
        indices = sorted(set(indices))
    results = evaluator.simple_evaluate(
        model=harness,
        tasks=[task],
        num_fewshot=0,
        batch_size=1,
        limit=limit,
        samples={TASK_NAME: indices} if indices is not None else None,
        log_samples=True,
        bootstrap_iters=0,
    )
    trace_ids = {doc_id: i for i, doc_id in enumerate(indices or [])}
    for sample in results["samples"][TASK_NAME]:
        doc_id = sample["doc_id"]
        sample["tie"] = harness.traces[trace_ids.get(doc_id, doc_id)]
    return results


def _adapter_info(adapter, revision):
    return {
        "model": CHECKPOINTS[adapter.name],
        "revision": getattr(adapter.model.config, "_commit_hash", None) or revision,
        "device": str(adapter.device),
        "hardware": torch.cuda.get_device_name(adapter.device)
        if adapter.device.type == "cuda"
        else "CPU",
        "dtype": str(adapter.model.dtype),
    }


def _summarize(samples):
    traces = [sample["tie"] for sample in samples]
    return {
        "examples": len(samples),
        "accuracy_percent": 100 * statistics.mean(s["exact_match"] for s in samples),
        "parse_failures": sum(sample["parse_failure"] for sample in samples),
        "mean_wall_seconds": statistics.mean(t["wall_seconds"] for t in traces),
        "forward_passes": {
            candidate["model"]: sum(t["candidates"][i]["forwards"] for t in traces)
            for i, candidate in enumerate(traces[0]["candidates"])
        },
        "relay_count": sum(r["winner"] is not None for t in traces for r in t["relays"]),
        "skipped_relays": sum(r["winner"] is None for t in traces for r in t["relays"]),
    }


def _run(adapters, revisions, mode, config, task, *, limit=None, indices=None):
    results = evaluate(TIESampler(adapters, config), task, limit=limit, indices=indices)
    return {
        "mode": mode,
        "sampler": asdict(config),
        "prompt": PROMPT,
        "models": {a.name: _adapter_info(a, revisions[a.name]) for a in adapters},
        "summary": _summarize(results["samples"][TASK_NAME]),
        "lm_eval": results,
    }


def _pilot(device, revisions, config):
    runs = {slots: {} for slots in (16, 32)}
    for name in CHECKPOINTS:
        adapter = load_adapter(name, device, revisions[name])
        for slots in runs:
            runs[slots][name] = _run(
                [adapter],
                revisions,
                name,
                replace(config, answer_slots=slots),
                make_task(pilot=True),
            )
        del adapter
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

    def pooled_key(slots):
        summaries = [run["summary"] for run in runs[slots].values()]
        return (
            -sum(summary["accuracy_percent"] for summary in summaries),
            sum(summary["parse_failures"] for summary in summaries),
            slots,
        )

    return {
        "mode": "pilot",
        "answer_slots": min(runs, key=pooled_key),
        "prompt": PROMPT,
        "runs": runs,
    }


def _compare(paths):
    runs = defaultdict(list)
    for path in paths:
        run = json.loads(path.read_text())
        mode = run["mode"]
        if mode not in PAPER_ACCURACY:
            raise ValueError(f"Expected a benchmark result, got {mode}")
        runs[mode].append(run)
    if runs.keys() != PAPER_ACCURACY.keys():
        raise ValueError("Comparison requires llada, dream, post, and tie results")
    tie = runs["tie"][0]
    sampler_defaults = asdict(TIESamplerConfig())
    doc_keys = None
    comparison = {}
    for mode, shards in runs.items():
        expected_config = {
            **sampler_defaults,
            **tie["sampler"],
            "interval": 16 if mode == "tie" else None,
        }
        samples = []
        hardware = []
        expected_models = {mode} if mode in CHECKPOINTS else set(CHECKPOINTS)
        for run in shards:
            if (
                run["prompt"] != tie["prompt"]
                or {**sampler_defaults, **run["sampler"]} != expected_config
                or run["models"].keys() != expected_models
                or any(
                    model["model"] != CHECKPOINTS[name]
                    or model["revision"] != tie["models"][name]["revision"]
                    for name, model in run["models"].items()
                )
            ):
                raise ValueError(f"{mode} used a different prompt, budget, or checkpoint")
            samples.extend(run["lm_eval"]["samples"][TASK_NAME])
            if run["models"] not in hardware:
                hardware.append(run["models"])
        keys = {s["doc_id"]: s["doc_hash"] for s in samples}
        if len(keys) != len(samples):
            raise ValueError(f"{mode} results contain overlapping test documents")
        if doc_keys is not None and doc_keys != keys:
            raise ValueError(f"{mode} used different test documents")
        doc_keys = keys
        summary = _summarize(samples)
        comparison[mode] = {
            **summary,
            "hardware_configurations": hardware,
            "paper_accuracy_percent": PAPER_ACCURACY[mode],
            "delta_percentage_points": summary["accuracy_percent"] - PAPER_ACCURACY[mode],
        }
    return {
        "mode": "report",
        "full_test": doc_keys.keys() == set(range(1319)),
        "answer_slots": tie["sampler"]["answer_slots"],
        "paper_llada_checkpoint": "GSAI-ML/LLaDA-1.5",
        "comparison": comparison,
    }


def main():
    defaults = TIESamplerConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=[*PAPER_ACCURACY, "pilot", "report"], required=True
    )
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--llada-revision")
    parser.add_argument("--dream-revision")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=defaults.generation_length,
        help="Initial generation budget, including the frozen answer delimiter",
    )
    parser.add_argument("--block-size", type=int, default=defaults.block_size)
    parser.add_argument(
        "--tokens-per-step",
        type=int,
        choices=[1],
        default=defaults.tokens_per_step,
        help="Number of tokens committed per model forward",
    )
    parser.add_argument("--answer-slots", type=int, choices=[16, 32])
    parser.add_argument("--pilot-result", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    if args.num_shards != 1 and (
        args.limit is not None or args.mode not in PAPER_ACCURACY
    ):
        parser.error("Sharding is available for benchmark modes without --limit")
    try:
        config = TIESamplerConfig(
            generation_length=args.max_new_tokens,
            answer_slots=args.answer_slots or defaults.answer_slots,
            block_size=args.block_size,
            interval=defaults.interval if args.mode == "tie" else None,
            tokens_per_step=args.tokens_per_step,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.mode != "report":
        try:
            _check_cuda_devices(args.devices)
        except (RuntimeError, ValueError) as error:
            parser.error(str(error))
    revisions = {"llada": args.llada_revision, "dream": args.dream_revision}
    if args.mode == "report":
        if not args.inputs:
            parser.error("--mode report requires the four --inputs result files")
        result = _compare(args.inputs)
    elif args.mode == "pilot":
        if len(args.devices) != 1:
            parser.error("The standalone pilot needs one device")
        result = _pilot(args.devices[0], revisions, config)
    else:
        models = [args.mode] if args.mode in CHECKPOINTS else list(CHECKPOINTS)
        if len(args.devices) == 1:
            args.devices *= len(models)
        if len(args.devices) != len(models):
            parser.error("Pass one shared device or one device per model")
        if args.pilot_result is not None:
            pilot = json.loads(args.pilot_result.read_text())
            if (
                pilot["mode"] != "pilot"
                or pilot["prompt"] != PROMPT
                or args.answer_slots not in (None, pilot["answer_slots"])
            ):
                parser.error("The pilot result must match the prompt and answer-slot setting")
            try:
                config = replace(config, answer_slots=pilot["answer_slots"])
            except ValueError as error:
                parser.error(str(error))
            for name, run in pilot["runs"][str(config.answer_slots)].items():
                model = run["models"][name]
                if model["model"] != CHECKPOINTS[name]:
                    parser.error(
                        f"The pilot used {model['model']}. Rerun it with {CHECKPOINTS[name]}."
                    )
                revisions[name] = revisions[name] or model["revision"]
        task = make_task()
        indices = None
        if args.num_shards > 1:
            size = len(task.test_docs())
            if args.num_shards > size:
                parser.error("--num-shards cannot exceed the number of test examples")
            indices = list(range(args.shard_index, size, args.num_shards))
        adapters = [
            load_adapter(name, device, revisions[name])
            for name, device in zip(models, args.devices)
        ]
        result = _run(
            adapters,
            revisions,
            args.mode,
            config,
            task,
            limit=args.limit,
            indices=indices,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output.parent, delete=False
    ) as destination:
        draft = Path(destination.name)
        try:
            json.dump(result, destination, indent=2, default=str, allow_nan=False)
            destination.write("\n")
            destination.close()
            draft.replace(args.output)
        finally:
            draft.unlink(missing_ok=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
