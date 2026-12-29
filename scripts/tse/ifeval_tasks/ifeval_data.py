"""Load the pinned Google IFEval JSONL for the local lm-eval task."""

import json
from pathlib import Path

from datasets import Dataset
from huggingface_hub import hf_hub_download


REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
FILENAME = "ifeval_input_data.jsonl"
DATA_DIRECTORY = Path(__file__).resolve().parents[3] / ".data" / "ifeval" / REVISION


def load_rows(path=None):
    if path is None:
        path = DATA_DIRECTORY / FILENAME
        if not path.is_file():
            path = hf_hub_download(
                repo_id="google/IFEval",
                repo_type="dataset",
                filename=FILENAME,
                revision=REVISION,
                local_dir=DATA_DIRECTORY,
            )
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_dataset(ifeval_jsonl=None, **_):
    rows = load_rows(ifeval_jsonl)
    # Datasets 4.2 cannot represent the heterogeneous kwargs as JSON in Arrow.
    # Store them as text and restore the original objects for the scorer.
    return {"train": Dataset.from_list([
        {**row, "kwargs": json.dumps(row["kwargs"], ensure_ascii=False)}
        for row in rows
    ])}


def process_results(doc, results):
    from lm_eval.tasks.ifeval.utils import process_results as score

    return score({**doc, "kwargs": json.loads(doc["kwargs"])}, results)
