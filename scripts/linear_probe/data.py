"""Run PYTHONHASHSEED=0 python data.py OUTPUT REPO REVISION to prepare Kudo Level 5."""
import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import _jsonnet

REVISION = "426e9aa86dfc187f5fa470c04027040e77ef9c6f"
SIZES = {"train": 100, "valid": 2000, "test": 2000, "probing_train": 10000}


def verify(repo, revision):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True).strip()

    if revision != REVISION or git("rev-parse", "HEAD") != revision:
        raise ValueError(f"Expected Kudo checkout at {REVISION}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Upstream tracked files have changed")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("Start Python with PYTHONHASHSEED=0")


def formatter(repo):
    # Load only the upstream formatter, avoiding unrelated Lightning and mmap dependencies.
    path = repo / "src/preprocessors.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DentakuPreProcessor")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "charctar_level_pre_tokenization")
    namespace = {}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    processor = SimpleNamespace(args=SimpleNamespace(question_first=False, eos_token="\n"),
                                prompt_func=lambda src, tgt: (src, tgt))
    return namespace[method.name].__get__(processor)


def convert(record, split, index):
    source = record["source"]
    compact = "".join(source.split())
    match = re.fullmatch(r"([a-z])=([0-9])([+-])([a-z]),([a-z])=([0-9])([+-])([a-z]),"
                         r"([a-z])=([0-9])([+-])([0-9]);([a-z])=\?", compact)
    if not match:
        raise ValueError(f"Unexpected Level 5 question {source}")
    a, i, op1, ref_b, b, j, op2, ref_c, c, k, op3, digit, query = match.groups()
    if (a, b, c) != (query, ref_b, ref_c) or len({a, b, c}) != 3:
        raise ValueError("Unexpected variable dependencies")
    labels = {q.strip().removesuffix("=").strip(): int(v) for q, v in
              zip(record["intermediate_questions"], record["intermediate_answers"], strict=True)}
    value = int(digit)
    for name, left, op in ((c, k, op3), (b, j, op2), (a, i, op1)):
        value = int(left) + (value if op == "+" else -value)
        if not 0 <= value <= 9 or labels[name] != value:
            raise ValueError(f"Upstream label mismatch for {name}")
    if labels[a] != int(record["original_answer"]):
        raise ValueError("Final answer mismatch")
    return dict(split=split, index=index, question=record["few_shot_context"] + source,
                source=source, reference=record["target"], literals=[i, op1, j, op2, k, op3, digit],
                first=labels[c], middle=labels[b], final=labels[a])


def prepare(out, repo, revision, *, sizes=None):
    verify(repo, revision)
    sys.path.insert(0, str(repo / "src"))
    from dentaku_dataset_generator import DentakuDatasetGenerator
    render = formatter(repo)
    root = repo / "experiments/preprocess"
    raw = out / "raw"
    raw.mkdir()
    demos, manifest, leaves, seen = [], {}, {}, set()
    with (out / "data.jsonl").open("x") as output:
        for split, count in (sizes or SIZES).items():
            config = root / f"configs/prepro_formula_config_3step_{split}.jsonnet"
            settings = json.loads(_jsonnet.evaluate_file(
                str(config), ext_vars=dict(ROOT=str(out.resolve()), CURRENT_DIR=str(root), TAG="preprocess")
            ))
            if settings["number_of_data"] != SIZES[split] or settings["pre_tokenization_method"] != "char":
                raise ValueError("Unexpected Kudo split settings")
            random.seed(settings["seed"])
            path = raw / Path(settings["output_dir"]).name
            excluded = [raw / Path(x).name for x in settings.get("exclude_dataset_paths", [])]
            few_shot = demos[:settings["number_of_few_shot_samples"]] if "few_shot_sample_dataset_path" in settings else None
            job = DentakuDatasetGenerator("NumericDataGenarator", Path(settings["config_file_path"]),
                                          count, path, excluded)
            resolved = job.question_generator.config_dict
            (raw / f"{split}.json").write_text(json.dumps(resolved, indent=2))
            job()
            leaves[split] = set()
            dataset = path / "dataset.jsonl"
            with job.raw_data_file_path.open() as lines, dataset.open("x") as stream:
                index = -1
                for index, line in enumerate(lines):
                    record = render(json.loads(line), few_shot)
                    record["tokenization_method"] = "char"
                    print(json.dumps(record), file=stream)
                    if split == "train":
                        demos.append(record)
                    if record["source"] in seen:
                        raise ValueError("Duplicate upstream source")
                    seen.add(record["source"])
                    if split in ("probing_train", "test"):
                        row = convert(record, split, index)
                        leaves[split].add("".join(row["literals"][-3:]))
                        print(json.dumps(row), file=output)
            if index + 1 != count:
                raise ValueError(f"Incomplete {split} split")
            manifest[split] = dict(rows=count, seed=resolved["seed"],
                                   sha256=hashlib.sha256(dataset.read_bytes()).hexdigest())
    report = dict(data_sha256=hashlib.sha256((out / "data.jsonl").read_bytes()).hexdigest(),
                  revision=revision, splits=manifest, unique_sources=len(seen),
                  shared_leaf_count=len(leaves["probing_train"] & leaves["test"]),
                  jsonnet=_jsonnet.__file__)
    print(json.dumps(report, indent=2))
    (out / "source.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    folder, source, commit = sys.argv[1:]
    prepare(Path(folder), Path(source).resolve(), commit)
