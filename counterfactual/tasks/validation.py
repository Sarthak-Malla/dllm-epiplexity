"""CPU input check via python -m counterfactual.experiments.validation --check."""
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import random
import re

TASKS = ("math_integer","mbpp")
SIZE = 512
SHARDS = {0:4,4:43,47:43}
CACHE = Path.home()/".cache/huggingface/datasets"
FILES = {
    "math_integer":CACHE/"HuggingFaceH4___math-500/default/0.0.0/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/math-500-test.arrow",
    "mbpp":CACHE/"google-research-datasets___mbpp/full/0.0.0/4bb6404fdc6cacfda99d4ac4205087b89d32030c/mbpp-validation.arrow",
}


@lru_cache(maxsize=2)
def cohort(task):
    from datasets import Dataset
    data = Dataset.from_file(str(FILES[task]))
    if task=="math_integer":
        available = [i for i,a in enumerate(data["answer"]) if re.fullmatch(r"-?[0-9]+",a)]
        return [data[i] for i in random.Random(910).sample(available,90)]
    if len(data)!=90:
        raise ValueError("Unexpected MBPP validation split")
    return list(data)


def numeric(text, answer):
    tail = text.rpartition(r"\boxed")[2]
    match = re.match(r"\s*\{\s*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)\s*\}",tail)
    return int(bool(match) and Decimal(match[1].replace(",",""))==Decimal(answer))


def code_grade(text, row):
    from .humaneval import passes
    block = re.search(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)",text,re.S|re.I)
    code = block[1] if block else text
    return passes("\n".join([row["test_setup_code"],code,*row["test_list"]]))


def prepare(task, index):
    row = cohort(task)[index]
    if task=="math_integer":
        user = row["problem"]+"\nShow your reasoning. Put the final numeric answer in \\boxed{}."
        doc = row["unique_id"]
        score = lambda text:numeric(text,row["answer"])
    else:
        user = (row["text"]+"\nExample test:\n"+row["test_list"][0]+
                "\nReturn only Python code defining the required function.")
        doc = row["task_id"]
        score = lambda text:code_grade(text,row)
    return ("<|startoftext|><|start_header_id|>user<|end_header_id|>\n\n"+user+
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",score,doc)
