"""Run python -m counterfactual.tasks.humaneval for CPU-only checks of the HumanEval adapter."""
from functools import lru_cache
from pathlib import Path
import random
import re
import subprocess
import sys


def passes(program):
    try:
        result = subprocess.run([sys.executable, "-I", "-S", str(Path(__file__).with_name("code_worker.py"))],
                                input=program, text=True, env={}, cwd="/", timeout=6,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.TimeoutExpired:
        return 0
    if result.stderr:
        raise RuntimeError(result.stderr[:1000])
    return int(result.returncode == 0)


@lru_cache(maxsize=1)
def dataset():
    from datasets import Dataset
    base = Path.home()/".cache/huggingface/datasets/openai___openai_humaneval/openai_humaneval/0.0.0"
    return Dataset.from_file(str(base/"7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval-test.arrow"))


def prepare_code(n, *, fresh=False):
    from lm_eval.tasks.humaneval.sanitize_utils import sanitize
    rows = dataset()
    original = random.Random(42).sample(range(len(rows)),64)
    if fresh:
        remaining = sorted(set(range(len(rows))) - set(original))
        original = random.Random(909).sample(remaining, 96)
    row = rows[original[n]]
    prefix = row["prompt"]
    text = ("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"
            "Complete the following python code:\n" + prefix.rstrip() +
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")

    @lru_cache(maxsize=32)
    def score(response):
        response = re.split(r"\n(?:class|#|if|print)", response)[0]
        body = response.split("```python\n",1)[-1].split("```",1)[0]
        candidate = sanitize(prefix+"\n"+body, row["entry_point"])
        return passes(candidate+"\n"+row["test"]+"\ncheck("+row["entry_point"]+")")

    return text, score, row["task_id"]


if __name__ == "__main__":
    import json
    assert passes("assert 1+1==2") and not passes("assert False")
    assert not passes("open('/etc/hostname')")
    root = Path(__file__).resolve().parents[3]/"tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/humaneval/b"
    with next(root.glob("run-*/*/samples*.jsonl")).open() as f:
        saved = {r["doc"]["task_id"]:r for r in map(json.loads,f)}
    for index in range(64):
        text, score, key = prepare_code(index)
        record = saved[key]
        assert text == record["arguments"]["gen_args_0"]["arg_0"], key
        if index < 2:
            assert score(record["doc"]["canonical_solution"]) == 1, key
            assert score("    raise AssertionError") == 0
    print("64 prompt matches and two positive/negative scoring pairs passed")
