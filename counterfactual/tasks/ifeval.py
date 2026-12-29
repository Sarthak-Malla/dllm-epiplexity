"""Optional IFEval follow-up. Check via python -m counterfactual.tests.diagnostic --inputs."""
import json
from pathlib import Path
import random


def ifeval_rows():
    file = Path.home()/".cache/huggingface/hub/datasets--google--IFEval/snapshots/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl"
    with file.open() as stream:
        return [json.loads(line) for line in stream]


def prepare(n):
    from langdetect import DetectorFactory
    from lm_eval.tasks.ifeval.utils import InputExample, test_instruction_following_strict
    DetectorFactory.seed = 0
    rows = ifeval_rows()
    row = rows[random.Random(42).sample(range(len(rows)),64)[n]]
    doc = InputExample(**row)
    text = "<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n" + doc.prompt.strip() + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    return text, lambda s: int(test_instruction_following_strict(doc,s).follow_all_instructions), doc.key
