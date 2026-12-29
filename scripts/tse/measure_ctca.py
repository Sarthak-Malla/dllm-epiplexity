"""Run with python scripts/tse/measure_ctca.py RESULT_PATH TASK accelerate launch ..."""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

from log_eval_to_wandb import resolve_result_path


def gpu_summary(path):
    samples = {}
    with path.open() as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            if len(row) != 4:
                continue
            _, uuid, utilization, memory = row
            try:
                point = float(utilization), float(memory)
            except ValueError:
                continue
            samples.setdefault(uuid, []).append(point)
    return {
        uuid: {
            "samples": len(points),
            "mean_utilization_pct": mean(util),
            "peak_utilization_pct": max(util),
            "mean_memory_mib": mean(memory),
            "peak_memory_mib": max(memory),
        }
        for uuid, points in samples.items()
        for util, memory in [zip(*points)]
    }


def main(result, task, command):
    folder = result.parent
    folder.mkdir(parents=True, exist_ok=True)
    gpu_path = folder / "gpu.csv"
    batch_path = folder / "batches.jsonl"
    batch_path.write_text("")
    # Resolve the two local model devices before timing, then release the CUDA contexts.
    devices = subprocess.check_output([
        sys.executable, "-c",
        "import torch; print(','.join('GPU-' + str(torch.cuda.get_device_properties(i).uuid)"
        ".removeprefix('GPU-') for i in (0, 1)))",
    ], text=True).strip()
    with gpu_path.open("w") as stream:
        monitor = subprocess.Popen([
            "stdbuf", "-oL", "nvidia-smi", "-i", devices,
            "--query-gpu=timestamp,uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits", "--loop=1",
        ], stdout=stream)
        start = time.perf_counter()
        try:
            subprocess.run(command, env=dict(os.environ, CTCA_BATCH_LOG=str(batch_path)), check=True)
        finally:
            wall = time.perf_counter() - start
            monitor.terminate()
            monitor.wait(timeout=10)

    scores = json.loads(resolve_result_path(result).read_text())["results"][task]
    metric = {"gsm8k_cot": "exact_match,flexible-extract",
              "humaneval_instruct": "pass@1,create_test"}[task]
    batches = [json.loads(line) for line in batch_path.read_text().splitlines()]
    metrics = {
        "task": task,
        "metric": metric,
        "accuracy_pct": 100 * scores[metric],
        "wall_seconds": wall,
        "generation_seconds": sum(b["seconds"] for b in batches),
        "examples": sum(b["examples"] for b in batches),
        "mean_steps_per_batch": mean(b["steps"] for b in batches),
        "extra_commits": sum(b["extra_commits"] for b in batches),
        "gpu": gpu_summary(gpu_path),
    }
    if "entropy_gated_commits" in batches[0]:
        gated = sum(b["entropy_gated_commits"] for b in batches)
        total = sum(b["total_commits"] for b in batches)
        metrics.update(
            entropy_gated_commits=gated,
            total_commits=total,
            entropy_gated_commit_pct=100 * gated / total,
        )
    if len(metrics["gpu"]) != 2:
        print("Warning: incomplete GPU telemetry. Check gpu.csv and Slurm stderr.", file=sys.stderr)
    report = json.dumps(metrics, indent=2)
    (folder / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
