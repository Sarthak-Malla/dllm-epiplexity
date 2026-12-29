"""GSM8K train prompts and grading. Check via python -m counterfactual.tests.diagnostic --inputs."""
import re
from pathlib import Path


def dataset():
    from datasets import Dataset
    cache = Path.home() / ".cache/huggingface"
    data = Dataset.from_file(str(cache / "datasets/gsm8k/main/0.0.0/740312add88f781978c0658806c59bc2815b9866/gsm8k-train.arrow"))
    return data


def prompt(question):
    prefix = Path(__file__).with_name("prefix.txt").read_text().rstrip()
    assert question not in prefix
    return prefix + "\n\nQ: " + question + "\nA:<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"


def extract(text):
    nums = re.findall(r"-?[$0-9.,]{2,}|-?[0-9]+", text)
    return nums[-1].replace("$", "").replace(",", "").removesuffix(".") if nums else ""


def prepare(n, gsm):
    row = gsm[n+100]
    target = row["answer"].rsplit("#### ",1)[1].strip().replace(",","")

    def grade(response):
        return int(extract(re.split(r"Q:|</s>|<\|im_end\|>", response)[0]) == target)

    return prompt(row["question"]), grade, n+100
