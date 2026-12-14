"""Stream study grades with the pinned lm-eval GSM8K task during generation."""

import json
from dataclasses import replace
from pathlib import Path

from lm_eval.tasks import get_task_dict
from lm_eval.utils import handle_non_serializable, hash_string


def score_response(task, request, response):
    instance = replace(request, resps=[response], filtered_resps={})
    for pipeline in task._filters:
        pipeline.apply([instance])
    grades = {
        name: float(task.process_results(request.doc, [answer])["exact_match"])
        for name, answer in instance.filtered_resps.items()
    }
    return instance.filtered_resps, grades


class StudyLog:
    def __init__(self, manifest, arm, output):
        self.output = Path(output)
        self.arm = arm
        settings = json.loads(Path(manifest).read_text())
        self.ids = settings["doc_ids"]
        self.trace_arm = settings.get("trace_arm", "prompt_a")
        self.diagnostic_ids = set(settings["diagnostic_ids"])
        self.task = get_task_dict(["gsm8k_cot"])["gsm8k_cot"]
        if len(self.task.eval_docs) != 1319:
            raise ValueError("The study expects the 1,319-example GSM8K test split")
        self.output.mkdir(parents=True, exist_ok=True)

    def record(self, request, response, seconds, trace):
        doc_id = self.ids[request.doc_id]
        if request.task_name != "gsm8k_cot" or request.doc != self.task.eval_docs[doc_id]:
            raise ValueError(f"Unexpected GSM8K request at document {doc_id}")
        answers, grades = score_response(self.task, request, response)
        doc_hash = hash_string(json.dumps(
            request.doc, indent=2, default=handle_non_serializable, ensure_ascii=False
        ))
        # Keep one complete line per question so the observer can safely tail the file.
        with (self.output / "questions.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps({
                "doc_id": doc_id,
                "doc_hash": doc_hash,
                "arm": self.arm,
                "response": response,
                "answers": answers,
                "grades": grades,
                "seconds": seconds,
                "trace": trace,
            }, ensure_ascii=False, allow_nan=False) + "\n")


def verify_saved_results(output):
    """Check streamed results against lm-eval outputs before marking an arm done."""
    output = Path(output)
    with (output / "questions.jsonl").open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file]
    by_id = {row["doc_id"]: row for row in records}
    files = list(output.rglob("samples_gsm8k_cot_*.jsonl"))
    if len(by_id) != len(records) or len(files) != 1:
        raise ValueError("Expected unique streamed questions and one lm-eval sample file")
    seen = set()
    with files[0].open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["doc_id"], row["filter"]
            record = by_id[key[0]]
            if (
                key in seen
                or record["doc_hash"] != row["doc_hash"]
                or [[record["response"]]] != row["resps"]
                or [record["answers"][key[1]]] != row["filtered_resps"]
                or record["grades"][key[1]] != row["exact_match"]
            ):
                raise ValueError(f"Streamed and lm-eval results differ for {key}")
            seen.add(key)
    expected = {(doc_id, name) for doc_id, row in by_id.items() for name in row["grades"]}
    if seen != expected:
        raise ValueError("lm-eval and streamed coverage differ")
    return len(by_id)
