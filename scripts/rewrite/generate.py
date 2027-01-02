"""Write one model's answers to a question set with lm-eval (GPU).

Submitted by the user through scripts/rewrite/slurms/generate.slurm.sh:
    python scripts/rewrite/generate.py SET MODEL VARIANT [--shard I/N] [--limit N]
Check the command and the first prompt without a GPU by adding --dry-run.
Variant 1 is the draft. Variants 2 to 4 only change the prompt (wording or order of the
examples), so that greedy runs differ and can vote. Output goes to
.logs/rewrite/drafts/SET/MODEL/vVARIANT. A finished shard is skipped.
"""

import argparse
import json
import runpy
import sys
from pathlib import Path

from tasks import MODELS, ROOT, RUNS, SETS, VARIANTS, read_folder

PATHS = {"llada": "GSAI-ML/LLaDA-8B-Instruct", "dream": "Dream-org/Dream-v0-Instruct-7B"}
SAME = "dtype=bfloat16,temperature_a=1.0,temperature=0.0,remasking=low_confidence,stochastic_transfer=false"
# Copied from examples/llada/eval.sh and examples/dream/eval.sh.
LLADA = "cfg_scale=0.0"
DREAM = "temperature=0.1,top_p=0.9,alg=entropy,dtype=bfloat16,add_bos_token=False"
README = {
    "humaneval": {"llada": f"max_new_tokens=512,steps=512,block_size=512,{LLADA},suppress_tokens=[126081],begin_suppress_tokens=[]",
                  "dream": f"max_new_tokens=768,steps=768,{DREAM}"},
    "mbpp": {"llada": f"max_new_tokens=256,steps=256,block_size=256,{LLADA},suppress_tokens=[],begin_suppress_tokens=[126081;126348]",
             "dream": f"max_new_tokens=1024,steps=1024,{DREAM}"},
}
README_SHOTS = {("mbpp", "llada"): 3}  # The other three use no examples.
# The other sets use the decoding of their saved runs: 437570 and 437571 (GSM8K), 535533 and 535534 (MATH500).
TSE = {
    "gsm8k_fresh": (f"max_new_tokens=256,steps=64,block_size=16,{SAME}", 5, 16),
    "math500": (f"max_new_tokens=512,steps=256,block_size=512,{SAME}", 5, 4),
    "math_fresh": (f"max_new_tokens=512,steps=256,block_size=512,{SAME}", 5, 4),
    "bbh": (f"max_new_tokens=256,steps=128,block_size=256,{SAME}", 0, 8),
}
WORDING = {
    "humaneval_llada": ("Complete the following python code:", "Finish the following Python function:",
                        "Write the body of the following Python function:", "Implement the function described below in Python:"),
    "humaneval_dream": ("Write a solution to the following problem and make sure that it passes the tests:",
                        "Complete the following Python function so that it passes the tests:",
                        "Implement the following Python function. It must pass the tests:",
                        "Solve the following programming problem in Python:"),
    "mbpp": ("You are an expert Python programmer, and here is your task:", "You write correct Python code. Here is your task:",
             "Solve the following Python programming task:", "Here is a programming task to solve in Python:"),
}


def config_of(name: str, model: str, variant: int) -> dict:
    """lm-eval task: an existing file plus the parts that change."""
    from lm_eval.utils import load_yaml_config
    import lm_eval

    harness, out = Path(lm_eval.__file__).parent / "tasks", {"task": f"rewrite_{name}_{model}_v{variant}"}
    base = name.split("_")[0]
    if base in README:
        out["include"] = str(harness / base / f"{base}_instruct_{model}.yaml")
        words = WORDING.get(f"{base}_{model}") or WORDING[base]
        text = load_yaml_config(out["include"], mode="simple")["doc_to_text"]
        if words[0] not in text:
            raise ValueError(f"{out['include']} no longer contains: {words[0]}")
        out["doc_to_text"] = text.replace(words[0], words[variant - 1])
    elif base == "gsm8k":
        out["include"] = str(ROOT / f"scripts/agreement/tasks/gsm8k_vote_p{variant}.yaml")
    elif base == "bbh":
        out["include"] = str(ROOT / "scripts/rewrite/tasks/bbh.yaml")
        out["doc_to_text"] = f"{{{{shots_{variant}}}}}Q: {{{{input}}}}\nA: Let's think step by step.\n"
    else:
        out["include"] = str(ROOT / ("scripts/crosscheck/tasks/math500_5shot.yaml" if variant == 1
                                     else f"scripts/conversion/tasks/conv_math500_r{variant - 1}.yaml"))
    if name.endswith("_fresh") or name == "bbh":
        data = ROOT / "scripts" / "rewrite" / "data" / f"{name}.jsonl"
        if not data.exists():
            raise FileNotFoundError(f"{data}. Run scripts/rewrite/freeze.py first")
        out |= {"dataset_path": "json", "dataset_name": None, "test_split": "test", "dataset_kwargs": {"data_files": {"test": str(data)}}}
    return out


def command_of(name: str, model: str, task: str, folder: Path) -> tuple[str, list[str]]:
    """(module to run, lm-eval options)."""
    base = name.split("_")[0]
    if base in README:
        module, kind, args, shots, batch = f"dllm.pipelines.{model}.eval", model, README[base][model], README_SHOTS.get((base, model), 0), 1
    else:
        module, kind, (args, shots, batch) = "dllm.pipelines.tse.eval", "tse_llada", TSE[name]
    options = ["--model", kind, "--model_args", f"pretrained={PATHS[model]},{args}", "--tasks", task,
               "--include_path", str(folder / "task"), "--num_fewshot", str(shots), "--batch_size", str(batch),
               "--apply_chat_template", "--log_samples", "--output_path", str(folder / "results.json")]
    if base in README:
        options.append("--confirm_run_unsafe_code")
    if SETS[name]["kind"] == "math":
        options += ["--gen_kwargs", "max_gen_toks=512"]
    return module, options


def first_prompt(config: dict, folder: Path, shots: int) -> str:
    from lm_eval.tasks import TaskManager, get_task_dict

    task = get_task_dict([config["task"]], TaskManager(include_path=str(folder / "task"), include_defaults=False))[config["task"]]
    task.set_config(key="num_fewshot", value=shots)
    doc = next(iter(task.test_docs() if not callable(getattr(task, "eval_docs", None)) else task.eval_docs))
    start = f"\n[answer starts with] {task.doc_to_prefix(doc)}" if task.config.gen_prefix else ""
    return f"{len(task.eval_docs)} questions\n{task.fewshot_context(doc, shots)}{start}"


def finish(run: Path, size: int) -> bool:
    """Mark a run as done once its shards cover every question."""
    if len(read_folder(run)) != size:
        return False
    (run / "done").touch()
    print(f"{run} is complete")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("set", choices=[n for n in SETS if n in TSE or n.split("_")[0] in README and "_" in n])
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("variant", type=int, choices=range(1, VARIANTS + 1))
    parser.add_argument("--shard", default="1/1", help="I/N runs every Nth question, starting with the Ith")
    parser.add_argument("--limit", type=int, help="Pilot on the first N questions, in a folder of its own")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    part, parts = map(int, args.shard.split("/"))
    run = RUNS / args.set / args.model / (f"v{args.variant}" + (f"-pilot{args.limit}" if args.limit else ""))
    folder = run / f"shard{part}of{parts}"
    if not 1 <= part <= parts:
        parser.error("--shard must be I/N with I from 1 to N")
    if args.dry_run:
        folder = run.parent / "dry-run" / f"v{args.variant}"
    elif list(folder.glob("samples_*.jsonl")):
        print(f"{folder} already done")
        if not args.limit:  # An earlier job may have stopped just before marking the run.
            finish(run, SETS[args.set]["size"])
        return
    (folder / "task").mkdir(parents=True, exist_ok=True)
    config = config_of(args.set, args.model, args.variant)
    (folder / "task" / "task.yaml").write_text(json.dumps(config, indent=2))  # JSON is valid YAML.
    module, options = command_of(args.set, args.model, config["task"], folder)
    if args.limit or parts > 1:
        ids = list(range(SETS[args.set]["size"]))[: args.limit][part - 1 :: parts]
        (folder / "samples.json").write_text(json.dumps({config["task"]: ids}))
        options += ["--samples", str(folder / "samples.json")]
    (folder / "command.json").write_text(json.dumps([module, *options], indent=2))
    print(" ".join([module, *options]), flush=True)
    if args.dry_run:
        print(first_prompt(config, folder, int(options[options.index("--num_fewshot") + 1])))
        return
    import dllm

    if not Path(dllm.__file__).is_relative_to(ROOT):
        raise RuntimeError(f"dllm comes from {dllm.__file__}. Put this worktree first on PYTHONPATH")
    sys.argv = [module, *options]
    runpy.run_module(module, run_name="__main__")
    if not args.limit:
        finish(run, SETS[args.set]["size"])


if __name__ == "__main__":
    main()
