"""Log a saved result with python -m dllm.pipelines.tie.wandb_logging RESULT.json."""

import argparse
import hashlib
import json
from pathlib import Path


def log_result(result_path: Path) -> None:
    import wandb

    payload = result_path.read_bytes()
    result = json.loads(payload)
    if result.get("mode") != "tie":
        raise ValueError("Expected a GSM8K result produced with --mode tie")

    run_id = hashlib.sha256(payload).hexdigest()[:16]
    summary = result["summary"]
    metrics = {
        f"gsm8k/{key}": value for key, value in summary.items() if key != "forward_passes"
    }
    metrics.update(
        {
            f"gsm8k/forward_passes/{name}": count
            for name, count in summary["forward_passes"].items()
        }
    )
    with wandb.init(
        entity="reproduction",
        project="tie",
        id=run_id,
        resume="allow",
        name=result_path.stem.replace("_", "-"),
        job_type="gsm8k-eval",
        config={
            "task": "gsm8k",
            "method": "tie-tcc",
            "models": result["models"],
            "sampler": result["sampler"],
            "result_file": result_path.name,
        },
    ) as run:
        run.summary.update(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    log_result(args.result)


if __name__ == "__main__":
    main()
