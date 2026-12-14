"""Prepare or run the paired GSM8K replay. Run python -m dllm.pipelines.tse.commit_replay --help."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess


DOC_ID = 264
TASK = "gsm8k_cot"
ROOT = Path(__file__).resolve().parents[3]


def read_row(path, predicate):
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if predicate(row):
                return row
    raise ValueError(f"Required GSM8K row is missing from {path}")


def write_json(path, payload):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def git_revision(directory):
    return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()


def source_revision():
    marker = ROOT / ".tse-source-revision"
    return marker.read_text().strip() if marker.exists() else git_revision(ROOT)


def source_hashes():
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((ROOT / "dllm/pipelines/tse").glob("*.py"))}


def prepare(studies, output):
    baseline = studies / "main-full-gsm8k/prompt_a"
    early = studies / "prompt-fusion-windows/early_fusion"
    a_prefix = studies / "prompt-window-sweep-quarters/window_4"
    paths = [p / "questions.jsonl" for p in (baseline, early, a_prefix)]
    for p in (baseline, early, a_prefix):
        if (p / "exit_status").read_text().strip() != "0":
            raise ValueError(f"Expected a verified completed run at {p}")
    match_doc = lambda row: row["doc_id"] == DOC_ID
    a, fused, reference = [read_row(path, match_doc) for path in paths]
    sample_file, = baseline.glob("*/samples_gsm8k_cot_*.jsonl")
    sample = read_row(sample_file, lambda row: match_doc(row) and row["filter"] == "flexible-extract")
    if len({row["doc_hash"] for row in (a, fused, reference, sample)}) != 1:
        raise ValueError("Archived runs disagree on the document identity")
    for row, active in ((reference, False), (fused, True)):
        step = row["trace"][0]
        if step["step"] != 0 or step["fusion_active"] != active:
            raise ValueError("Archived first commits are incompatible with the replay")
    a_step, fused_step = [list(zip(row["trace"][0]["committed_positions"],
                                   row["trace"][0]["committed_token_ids"]))
                          for row in (reference, fused)]
    dropped = set(a_step) - set(fused_step)
    added = set(fused_step) - set(a_step)
    if len(a_step) != 4 or len(fused_step) != 4 or len(dropped) != 1 or len(added) != 1:
        raise ValueError("The archived branches must differ by exactly one commit")
    if (a["grades"]["flexible-extract"], fused["grades"]["flexible-extract"], sample["target"]) != (1, 0, "400"):
        raise ValueError("Archived answers do not match the question 264 case")
    result_file, = baseline.glob("*/results_*.json")
    result = json.loads(result_file.read_text())
    generation = dict(item.split("=", 1) for item in result["config"]["model_args"].split(","))
    model_args = {k: v for k, v in generation.items() if not k.startswith("study_")}
    required = {"steps":"64", "max_new_tokens":"256", "block_size":"256",
                "position_source":"a", "token_source":"a"}
    if any(model_args.get(k) != v for k, v in required.items()) or model_args.get("pretrained_b"):
        raise ValueError("Archived A differs from the requested 64-step single-view baseline")
    for key in ("steps", "max_new_tokens", "block_size"):
        model_args[key] = int(model_args[key])
    if "alpha" in model_args:
        model_args["alpha"] = float(model_args["alpha"])
    for key in ("temperature_a","temperature_b"):
        model_args[key] = float(model_args[key])
    seeds = {k: result["config"][k] for k in
             ("random_seed","numpy_seed","torch_seed","fewshot_seed")}
    if set(seeds.values()) != {0} or int(result["config"]["batch_size"]) != 1:
        raise ValueError("Expected the archived single-item evaluation at seed 0")
    harness_revision = git_revision(ROOT / "lm-evaluation-harness")
    archive_manifest = json.loads((baseline.parent / "manifest.json").read_text())
    if harness_revision != archive_manifest["harness_revision"]:
        raise ValueError("The pinned evaluation harness differs from the archived harness")
    plan = dict(
        doc_id=DOC_ID, doc_hash=a["doc_hash"], prompt_hash=sample["prompt_hash"], target=sample["target"],
        question=sample["doc"]["question"], model_args=model_args, seeds=seeds,
        fewshot=result["configs"][TASK]["num_fewshot"], archived_control_answer=a["answers"],
        archived_control_reply=a["response"], archived_fusion_answer=fused["answers"],
        archived_fusion_reply=fused["response"], expected_a_commit=a_step,
        remove=dropped.pop(), insert=added.pop(),
        source_revision=source_revision(), harness_revision=harness_revision,
        source_sha256=source_hashes(), archives=[str(p) for p in (*paths, sample_file, result_file)],
    )
    if plan["fewshot"] != 5:
        raise ValueError("Expected five demonstrations in archived A")
    write_json(output,plan)


class CommitReplay:
    """Record A's choices and intervene at one slot of the first update."""

    def __init__(self, plan, change):
        self.expected = {tuple(pair) for pair in plan["expected_a_commit"]}
        self.remove, self.insert = tuple(plan["remove"]), tuple(plan["insert"])
        self.change = change
        self.records = []

    def __call__(self, step, positions, tokens):
        natural = list(zip(positions[0].tolist(), tokens[0].tolist()))
        if positions.shape[0] != 1 or step != len(self.records):
            raise RuntimeError("Replay must see each step once for a single example")
        if step == 0 and set(natural) != self.expected:
            raise RuntimeError(f"A's first commit differs from the archive: {natural}")
        actual = natural.copy()
        if step == 0 and self.change:
            index = natural.index(self.remove)
            if self.insert[0] in positions[0].tolist():
                raise RuntimeError("The replacement position is already selected")
            positions, tokens = positions.clone(), tokens.clone()
            positions[0,index], tokens[0,index] = self.insert
            actual[index] = self.insert
        self.records.append({"step":step,"a_proposed":natural,"committed":actual})
        return positions,tokens


def normalized_number(text):
    return re.sub(r"[$,\s]", "", text).rstrip(".")


def run(plan_path, output):
    import torch
    from lm_eval import simple_evaluate
    from dllm.pipelines.tse.eval import LLaDATSEEvalHarness

    plan = json.loads(plan_path.read_text())
    if (source_revision() != plan["source_revision"] or source_hashes() != plan["source_sha256"]
            or git_revision(ROOT / "lm-evaluation-harness") != plan["harness_revision"]):
        raise ValueError("The replay source or evaluation harness differs from the manifest")
    output.mkdir()
    write_json(output / "plan.json", plan)
    torch.cuda.init()
    harness = LLaDATSEEvalHarness(**plan["model_args"], batch_size=1, device="cuda")
    mask_id = harness.tokenizer.mask_token_id
    pos, token = plan["insert"]
    if not (0 <= pos < harness.sampler_config.max_new_tokens and
            0 <= token < harness.model.config.vocab_size and token != mask_id and
            token not in harness.sampler_config.suppress_tokens):
        raise ValueError("The inserted position or token is invalid")
    seeds = plan["seeds"]
    branches = {}
    for name, change in (("control",False),("one_swap",True)):
        replay = CommitReplay(plan, change)
        harness.sampler.commit_transform = replay
        result = simple_evaluate(
            model=harness, tasks=[TASK], samples={TASK:[plan["doc_id"]]}, num_fewshot=plan["fewshot"],
            batch_size=1, apply_chat_template=True, log_samples=True, bootstrap_iters=0,
            random_seed=seeds["random_seed"], numpy_random_seed=seeds["numpy_seed"],
            torch_random_seed=seeds["torch_seed"], fewshot_random_seed=seeds["fewshot_seed"],
        )
        sample_rows = result["samples"][TASK]
        filters = {row["filter"]:row for row in sample_rows}
        if (set(filters) != {"flexible-extract","strict-match"} or len(sample_rows) != 2
                or any(row["doc_hash"] != plan["doc_hash"] or row["prompt_hash"] != plan["prompt_hash"] or
                       row["target"] != plan["target"] for row in sample_rows)):
            raise RuntimeError("Replay did not score the archived question and prompt")
        if len(replay.records) != 64 or any(len(r["committed"]) != 4 for r in replay.records):
            raise RuntimeError("Replay did not record the expected 64 four-token commits")
        positions = [pos for r in replay.records for pos,_ in r["committed"]]
        if set(positions) != set(range(256)):
            raise RuntimeError("Replay committed a position more than once or left a mask")
        flexible = filters["flexible-extract"]
        branches[name] = dict(response=flexible["resps"][0][0],
                              answers={f:s["filtered_resps"][0] for f,s in filters.items()},
                              grades={f:s["exact_match"] for f,s in filters.items()})
        write_json(output / f"{name}.json", dict(**branches[name], commits=replay.records, samples=sample_rows))
        print(name, branches[name]["answers"], flush=True)
        if not change and (not flexible["exact_match"] or normalized_number(flexible["filtered_resps"][0])
                           != normalized_number(plan["archived_control_answer"]["flexible-extract"])):
            raise RuntimeError("Control failed to reproduce A's archived numeric answer")
    answer = normalized_number(branches["one_swap"]["answers"]["flexible-extract"])
    fused_answer = normalized_number(plan["archived_fusion_answer"]["flexible-extract"])
    verdict = ("reproduced_archived_fusion_error" if answer == fused_answer else
               "remained_correct" if branches["one_swap"]["grades"]["flexible-extract"] else
               "produced_a_different_error")
    write_json(output / "summary.json", dict(doc_id=plan["doc_id"], target=plan["target"],
               remove=plan["remove"], insert=plan["insert"], branches=branches, verdict=verdict,
               control_text_matches_archive=branches["control"]["response"]==plan["archived_control_reply"]))
    print(verdict, flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    command=parser.add_subparsers(dest="command",required=True)
    for action in ("prepare","run"):
        entry=command.add_parser(action)
        entry.add_argument("input",type=Path)
        entry.add_argument("output",type=Path)
    args=parser.parse_args()
    (prepare if args.command == "prepare" else run)(args.input.resolve(),args.output.resolve())


if __name__ == "__main__":
    main()
