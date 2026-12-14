"""Prepare or watch a GSM8K study with python scripts/tse/gsm8k_study.py --help."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import socket
import subprocess
import time
import warnings
from collections import defaultdict
from contextlib import suppress
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("prompt_a", "prompt_b", "full_fusion")
WINDOW_ARMS = ("early_fusion", "late_fusion")
WINDOW_PERCENTAGES = {
    "window_1": (0, 25),
    "window_2": (25, 50),
    "window_3": (50, 75),
    "window_4": (75, 100),
}
FILTER = "flexible-extract"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"
MODEL_B = "GSAI-ML/LLaDA-1.5"
REVISION_B = "84346fd91ba60252d260022201ad6fc5a3468fb2"
ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/tse/gsm8k_slurm.sh"
SWEEP_LAUNCHER = ROOT / "scripts/tse/gsm8k_window_sweep_slurm.sh"
SCHEDULING_DIRECTIVE = re.compile(
    rb"^\s*#SBATCH\s+(?:--(?:partition|qos|exclude|nodelist|constraint|time)(?=[=\s])"
    rb"|-[pqxwCt](?=[=\s]))"
)


def early_disagreement(trace):
    # Older manifests can still reproduce their original first-block plots.
    early = [
        step["jsd"] for step in trace
        if step.get("progress_bin", step.get("block_start")) == 0
    ]
    if not early:
        raise ValueError("Missing early denoising trace")
    return float(np.mean(early))


def prepare(directory, pilot, include_pilot=False):
    from huggingface_hub import snapshot_download

    if directory.exists():
        raise FileExistsError(directory)
    if include_pilot and pilot is None:
        raise ValueError("--include-pilot requires a verified --from-pilot directory")
    pilot_ids = list(range(20))
    ids = pilot_ids if pilot is None else list(range(0 if include_pilot else 20, 1319))
    edges = []
    if pilot is not None:
        pilot_settings = json.loads((pilot / "manifest.json").read_text())
        if pilot_settings.get("decoding_mode") != "full_canvas":
            raise ValueError("Run a full-canvas pilot before preparing the main study")
        pilot_rows = read_rows(pilot / "prompt_a" / "questions.jsonl")
        if pilot_settings["phase"] != "pilot" or not all(
            finished(pilot, arm) == 0 for arm in ARMS
        ) or set(pilot_rows) != set(pilot_ids):
            raise ValueError("Provide a verified 20-question pilot directory")
        edges = sorted(set(np.quantile(
            [early_disagreement(row["trace"]) for row in pilot_rows.values()], [.25, .5, .75]
        ).tolist()))
    # Use the cached snapshot directly so every parallel worker loads the same files.
    snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    required = {"config.json", "tokenizer.json", *index["weight_map"].values()}
    if any(not (snapshot / name).is_file() for name in required):
        raise ValueError(f"Incomplete checkpoint snapshot at {snapshot}")
    manifest = {
        "phase": "pilot" if pilot is None else "main",
        "task": "gsm8k_cot",
        "decoding_mode": "full_canvas",
        "progress_bin_percent": 10,
        "doc_ids": ids,
        "diagnostic_ids": pilot_ids if pilot is None else list(range(20, 30)),
        "bin_edges": edges,
        "pilot": str(pilot) if pilot is not None else None,
        "pilot_overlap_ids": pilot_ids if include_pilot else [],
        "checkpoint": MODEL,
        "snapshot": str(snapshot),
        "worktree_revision": git_revision(ROOT),
        "harness_revision": git_revision(ROOT / "lm-evaluation-harness"),
        "source_sha256": source_hashes(),
        "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
    }
    if pilot is not None:
        pins = ("snapshot", "worktree_revision", "harness_revision", "progress_bin_percent")
        if any(manifest[key] != pilot_settings[key] for key in pins) or (
            generation_hashes(manifest) != generation_hashes(pilot_settings)
        ):
            raise ValueError("Generation settings or checkpoint changed after the pilot")
    write_manifest(directory, manifest)
    print(f"Prepared {manifest['phase']} at {directory}")


def prepare_cross_checkpoint(directory, baseline, smoke):
    from huggingface_hub import snapshot_download

    if directory.exists():
        raise FileExistsError(directory)
    archived = json.loads((baseline / "manifest.json").read_text())
    expected_ids = list(range(1319))
    harness_revision = git_revision(ROOT / "lm-evaluation-harness")
    if (archived["doc_ids"] != expected_ids or archived["checkpoint"] != MODEL
            or archived["harness_revision"] != harness_revision
            or finished(baseline, "prompt_a") != 0):
        raise ValueError("Provide the completed LLaDA-8B-Instruct baseline from the same harness")
    result_path, = (baseline / "prompt_a").glob("*/results_*.json")
    result = json.loads(result_path.read_text())
    config = result["config"]
    generation = dict(piece.split("=", 1) for piece in config["model_args"].split(","))
    required = {
        "pretrained": archived["snapshot"], "dtype": "bfloat16", "max_new_tokens": "256",
        "steps": "64", "block_size": "256", "position_source": "a", "token_source": "a",
        "temperature_a": "1.0", "instruction_a": "Solve step by step.", "suppress_tokens": "",
    }
    if (any(generation.get(key, "") != value for key, value in required.items())
            or any(config.get(key) != 0 for key in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"))
            or int(config["batch_size"]) != 1
            or result["configs"]["gsm8k_cot"]["num_fewshot"] != 5):
        raise ValueError("Archived A uses different generation settings")

    archive_rows = read_rows(baseline / "prompt_a" / "questions.jsonl")
    if archive_rows.keys() != set(expected_ids) or any(row["arm"] != "prompt_a" for row in archive_rows.values()):
        raise ValueError("Archived A is missing verified question rows")

    snapshot_b = Path(snapshot_download(MODEL_B, revision=REVISION_B, local_files_only=True))
    for snapshot in (Path(archived["snapshot"]), snapshot_b):
        index = json.loads((snapshot / "model.safetensors.index.json").read_text())
        required_files = {"config.json", "tokenizer.json", *index["weight_map"].values()}
        if any(not (snapshot / name).is_file() for name in required_files):
            raise ValueError(f"Incomplete checkpoint snapshot at {snapshot}")

    ids = [0, 1318] if smoke else expected_ids
    manifest = {
        **archived,
        "phase": "smoke" if smoke else "main",
        "doc_ids": ids,
        "diagnostic_ids": ids if smoke else list(range(20, 30)),
        "bin_edges": [],
        "pilot": None,
        "pilot_overlap_ids": [] if smoke else list(range(20)),
        "checkpoint_b": MODEL_B,
        "snapshot_b": str(snapshot_b),
        "trace_arm": "full_fusion",
        "archived_baseline": str(baseline),
        "instruction": generation["instruction_a"],
        "worktree_revision": git_revision(ROOT),
        "harness_revision": harness_revision,
        "source_sha256": source_hashes(),
        "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
    }
    write_manifest(directory, manifest)
    copied_a = directory / "prompt_a"
    copied_a.mkdir()
    with (copied_a / "questions.jsonl").open("w") as log:
        for doc_id in ids:
            log.write(json.dumps({**archive_rows[doc_id], "trace": []}) + "\n")
    write_exit_status(copied_a, 0)
    print(f"Prepared {manifest['phase']} with verified A scores at {directory}")


def write_manifest(directory, manifest):
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (directory / "samples.json").write_text(json.dumps({manifest["task"]: manifest["doc_ids"]}) + "\n")


def resolve_window_intervals(steps):
    # Round shared boundaries half up so no step is skipped or counted twice.
    return {
        arm: f"{(steps * lower + 50) // 100}:{(steps * upper + 50) // 100}"
        for arm, (lower, upper) in WINDOW_PERCENTAGES.items()
    }


def prepare_windows(directory, archive, equal_budget=False, decoding_steps=None):
    archived = json.loads((archive / "manifest.json").read_text())
    summary = json.loads((archive / "summary.json").read_text())
    ids = list(range(1319))
    if (
        not summary["metrics"]["final"] or archived["doc_ids"] != ids
        or archived["decoding_mode"] != "full_canvas"
        or archived["progress_bin_percent"] != 10
        or archived["harness_revision"] != git_revision(ROOT / "lm-evaluation-harness")
    ):
        raise ValueError("Provide a verified full-canvas GSM8K archive from this harness")
    result_path, = (archive / "full_fusion").glob("*/results_*.json")
    result = json.loads(result_path.read_text())
    config = result["config"]
    model_args = ",".join(
        arg for arg in config["model_args"].split(",")
        if not arg.startswith(("study_manifest=", "study_arm=", "study_output="))
    )
    generation = dict(arg.split("=", 1) for arg in model_args.split(","))
    required = {
        "pretrained": archived["snapshot"], "dtype": "bfloat16", "max_new_tokens": "256",
        "steps": "64", "block_size": "256", "position_source": "fused", "token_source": "fused",
        "alpha": "0.5", "temperature_a": "1.0", "temperature_b": "1.0",
    }
    if (
        any(generation.get(key) != value for key, value in required.items())
        or generation.get("pretrained_b") != archived.get("snapshot_b")
        or any(config.get(key) != 0 for key in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"))
        or int(config["batch_size"]) != 1
        or result["configs"]["gsm8k_cot"]["num_fewshot"] != 5
    ):
        raise ValueError("Archived full fusion uses different generation settings")
    for snapshot in (archived["snapshot"], archived.get("snapshot_b")):
        if snapshot is not None and not Path(snapshot).is_dir():
            raise ValueError(f"Checkpoint is unavailable at {snapshot}")
    references = {}
    for arm in ("prompt_a", "full_fusion"):
        path = archive / arm / "questions.jsonl"
        if finished(archive, arm) != 0 or read_rows(path).keys() != set(ids):
            raise ValueError(f"Missing verified archive rows for {arm}")
        references[arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    archive_steps = int(generation["steps"])
    steps = archive_steps if decoding_steps is None else decoding_steps
    canvas_size = int(generation["max_new_tokens"])
    if not 8 <= steps <= canvas_size:
        raise ValueError(f"Use between 8 and {canvas_size} decoding steps")
    live_controls = ["prompt_a", "full_fusion"] if steps != archive_steps else []
    generation["steps"] = str(steps)
    write_manifest(directory, {
        **archived, "phase": "fusion_windows", "diagnostic_ids": [],
        "window_archive": str(archive), "window_reference_sha256": references,
        "archived_model_args": model_args,
        "window_model_args": ",".join(f"{key}={value}" for key, value in generation.items()),
        "decoding_steps": steps,
        "window_controls": live_controls,
        **({
            "fusion_interval_percentages": WINDOW_PERCENTAGES,
            "fusion_intervals": resolve_window_intervals(steps),
        } if equal_budget else {}),
        # Controls only need their final grades. Window arms always trace.
        **({"trace_arm": ""} if live_controls else {}),
        "worktree_revision": git_revision(ROOT), "source_sha256": source_hashes(),
        "launcher_sha256": hashlib.sha256(LAUNCHER.read_bytes()).hexdigest(),
        **({"sweep_launcher_sha256": hashlib.sha256(SWEEP_LAUNCHER.read_bytes()).hexdigest()}
           if equal_budget else {}),
    })
    print(f"Prepared {'four adjacent fusion windows' if equal_budget else 'early and late fusion'} at {directory}")


def git_revision(path):
    export_revision = ROOT / ".tse-source-revision"
    if path == ROOT and export_revision.is_file():
        return export_revision.read_text().strip()
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def source_hashes():
    files = list((ROOT / "dllm/pipelines/tse").glob("*.py"))
    files += [Path(__file__), ROOT / "dllm/pipelines/__init__.py", ROOT / "dllm/utils/models.py"]
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
    hashes[str(LAUNCHER.relative_to(ROOT))] = launcher_source_hash(LAUNCHER.read_bytes())
    hashes[str(SWEEP_LAUNCHER.relative_to(ROOT))] = launcher_source_hash(SWEEP_LAUNCHER.read_bytes())
    return hashes


def generation_hashes(manifest):
    reporting_script = str(Path(__file__).resolve().relative_to(ROOT))
    return {
        path: digest for path, digest in manifest["source_sha256"].items()
        if path != reporting_script
    }


def launcher_source_hash(content):
    # Queue placement can change between submissions. Keep the exact launcher
    # hash in the manifest for audit, and pin the behavior-bearing lines here.
    source = b"".join(
        line for line in content.splitlines(keepends=True)
        if not SCHEDULING_DIRECTIVE.match(line)
    )
    return hashlib.sha256(source).hexdigest()


def check_manifest(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    samples = json.loads((directory / "samples.json").read_text())
    current = source_hashes()
    recorded = manifest["source_sha256"]
    differences = sorted(
        path for path in current.keys() | recorded.keys()
        if current.get(path) != recorded.get(path)
    )
    if manifest["worktree_revision"] != git_revision(ROOT):
        differences.append("worktree revision")
    if manifest["harness_revision"] != git_revision(ROOT / "lm-evaluation-harness"):
        differences.append("evaluation harness revision")
    if samples != {manifest["task"]: manifest["doc_ids"]}:
        differences.append("sample list")
    if differences:
        raise ValueError(
            f"Study manifest differs in {', '.join(differences)}. "
            "Prepare a fresh study directory before submitting."
        )


def finished(directory, arm):
    path = directory / arm / "exit_status"
    return int(path.read_text()) if path.exists() else None


def read_rows(path, records=None, offset=0):
    result = {} if records is None else records
    if path.exists():
        with path.open("rb") as file:
            file.seek(offset)
            while (line := file.readline()).endswith(b"\n"):
                row = json.loads(line)
                doc_id = row["doc_id"]
                if doc_id in result:
                    raise ValueError(f"Duplicate question {doc_id} in {path}")
                result[doc_id] = row
                offset = file.tell()
    return result if records is None else offset


def interval(fixes, breaks, total):
    if not total:
        return None
    counts = [breaks, total - fixes - breaks, fixes]
    draws = np.random.default_rng(0).multinomial(total, np.array(counts) / total, 2000)
    return (np.quantile((draws[:, 2] - draws[:, 0]) / total, [.025, .975])).tolist()


def compare(records, edges, final, trace_arm="prompt_a"):
    reference = records[trace_arm]
    fusion = records["full_fusion"]
    comparisons = {}
    for baseline in ARMS[:2]:
        arm = records[baseline]
        bins = [{"n": 0, "fixes": 0, "breaks": 0} for _ in range(len(edges) + 1)]
        curves = defaultdict(lambda: defaultdict(list))
        paired_ids = sorted(reference.keys() & arm.keys() & fusion.keys())
        for doc_id in paired_ids:
            if len({r[doc_id]["doc_hash"] for r in (reference, arm, fusion)}) != 1:
                raise ValueError(f"Question hashes differ for {doc_id}")
            start = reference[doc_id]["trace"]
            delta = int(fusion[doc_id]["grades"][FILTER] - arm[doc_id]["grades"][FILTER])
            outcome = {-1: "Broken", 0: "Unchanged", 1: "Fixed"}[delta]
            group = bins[np.searchsorted(edges, early_disagreement(start), side="right")]
            group["n"] += 1
            group["fixes"] += delta == 1
            group["breaks"] += delta == -1
            stages = defaultdict(list)
            for step in start:
                metrics = [
                    step["jsd"], step["top32_jsd"], step["top_token_disagreement"],
                ]
                progress = step["fraction_filled"]
                if "progress_bin" in step:
                    progress = (step["progress_bin"] + 1) / 10
                    changes = step["changes"]["a" if baseline == "prompt_a" else "b"]
                    metrics.extend(
                        changes[name] / step["fusion_commits"]
                        for name in ("positions_added", "tokens_changed")
                    )
                stages[progress].append(metrics)
            for progress, values in stages.items():
                curves[outcome][progress].append(np.mean(values, axis=0))
        for group in bins:
            if final:
                group["net_gain_ci"] = interval(group["fixes"], group["breaks"], group["n"])
        fixes = sum(group["fixes"] for group in bins)
        breaks = sum(group["breaks"] for group in bins)
        comparisons[baseline] = {
            "n": len(paired_ids),
            "fixes": fixes,
            "breaks": breaks,
            "net_gain_ci": interval(fixes, breaks, len(paired_ids)) if final else None,
            "bins": bins,
            "curves": {
                outcome: {x: np.mean(values, axis=0).tolist() for x, values in points.items()}
                for outcome, points in curves.items()
            },
        }
    return comparisons


def make_plots(comparisons, edges, directory, final, full_canvas, trace_arm="prompt_a"):
    rows = 3 if full_canvas else 2
    traces, trace_axes = plt.subplots(rows, 2, figsize=(10, 3 * rows), layout="constrained")
    outcomes, outcome_axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    phase = "Final" if final else "Live"
    cross_checkpoint = trace_arm == "full_fusion"
    trajectory = "fusion" if cross_checkpoint else "prompt A"
    baselines = {"prompt_a": "LLaDA-8B-Instruct", "prompt_b": "LLaDA-1.5"} if cross_checkpoint else {}
    traces.suptitle(f"{phase} disagreement on the {trajectory} trajectory")
    early = "Early (0–10% filled)" if full_canvas else "First-block"
    outcomes.suptitle(f"{phase} fusion outcomes by {early.lower()} JSD on the {trajectory} trajectory")
    colors = {"Fixed": "#16805a", "Broken": "#bb403a", "Unchanged": "#516479"}
    bounds = [0, *edges, float(np.log(2))]
    labels = [
        f"{lower:.3g}–{upper:.3g}" for lower, upper in zip(bounds, bounds[1:])
    ]
    for index, (baseline, result) in enumerate(comparisons.items()):
        baseline_label = baselines.get(baseline, baseline)
        trace_axes[0, index].set_title(f"Fusion vs {baseline_label} (n={result['n']})")
        for outcome, series in result["curves"].items():
            x = sorted(series)
            full, top32, top_token, *commit_changes = np.array([series[k] for k in x]).T
            color = colors[outcome]
            trace_axes[0, index].plot(x, full, color=color, label=f"{outcome}, full")
            trace_axes[0, index].plot(x, top32, "--", color=color, label=f"{outcome}, top-32")
            trace_axes[1, index].plot(x, top_token, color=color)
            if full_canvas:
                position_changes, token_changes = commit_changes
                trace_axes[2, index].plot(x, position_changes, color=color)
                trace_axes[2, index].plot(x, token_changes, "--", color=color)
        if result["curves"]:
            trace_axes[0, index].legend(fontsize="small", ncol=2)
        trace_axes[0, index].set_ylabel("Mean JSD (nats)")
        trace_axes[1, index].set_ylabel("Top-token disagreement")
        if full_canvas:
            ticks = [value / 10 for value in range(1, 11)]
            labels_percent = [str(value) for value in range(10, 101, 10)]
            for ax in trace_axes[:, index]:
                ax.set_xticks(ticks, labels_percent)
            trace_axes[2, index].set(
                xlabel="End of fill stage (%)",
                ylabel="Fraction of fusion commits",
                title="Different positions (solid) or changed tokens (dashed)",
            )
        else:
            trace_axes[1, index].set_xlabel("Fraction of answer filled")

        ax = outcome_axes[index]
        bins = result["bins"]
        x = np.arange(len(bins))
        for name, label, offset in (("fixes", "Fixed", -.19), ("breaks", "Broken", .19)):
            rates = [group[name] / group["n"] if group["n"] else 0 for group in bins]
            ax.bar(x + offset, rates, .38, label=label, color=colors[label])
        ax.set_xticks(x, [f"{label}\nn={group['n']}" for label, group in zip(labels, bins)])
        ax.set(title=f"Fusion vs {baseline_label}", xlabel=f"{early} JSD (nats)", ylabel="Fraction of questions")
        if final:
            paired = ax.twinx()
            for point, group in zip(x, bins):
                if group["n"]:
                    net = (group["fixes"] - group["breaks"]) / group["n"]
                    low, high = group["net_gain_ci"]
                    paired.plot([point, point], [low, high], color="black")
                    paired.plot(point, net, marker="o", color="black")
            paired.set(ylim=(-1, 1), ylabel="Net gain (dot, 95% CI)")
        ax.legend()
    paths = {}
    for name, figure in (("decoding_disagreement", traces), ("fusion_outcomes", outcomes)):
        path = directory / f"{name}.png"
        temporary = path.with_suffix(".tmp.png")
        figure.savefig(temporary, dpi=140)
        temporary.replace(path)
        plt.close(figure)
        paths[name] = path
    return paths


def summarize(records, comparisons, final, trace_arm="prompt_a"):
    stats = {"final": final}
    for arm, rows in records.items():
        stats[f"{arm}/completed"] = len(rows)
        for metric in (FILTER, "strict-match"):
            if rows:
                stats[f"{arm}/{metric}"] = float(np.mean([r["grades"][metric] for r in rows.values()]))
    for arm, result in comparisons.items():
        for key in ("n", "fixes", "breaks"):
            stats[f"fusion_vs_{arm}/{key}"] = result[key]
        if result["n"]:
            stats[f"fusion_vs_{arm}/net_gain"] = (
                result["fixes"] - result["breaks"]
            ) / result["n"]
    steps = [step for row in records[trace_arm].values() for step in row["trace"]]
    if steps:
        for key in ("jsd", "top32_jsd", "top32_union_mass_a", "top32_union_mass_b"):
            stats[f"trace/{key}"] = float(np.mean([s[key] for s in steps]))
        stats["trace/top32_mean_shortfall"] = stats["trace/jsd"] - stats["trace/top32_jsd"]
        stats["trace/fusion_commit_outside_top32_rate"] = sum(
            step["fusion_commits_outside_top32_union"] for step in steps
        ) / sum(step["fusion_commits"] for step in steps)
    return stats


def summarize_nonpilot(records, edges, pilot_ids, trace_arm="prompt_a", final=True):
    held_out = {
        arm: {doc_id: row for doc_id, row in rows.items() if doc_id not in pilot_ids}
        for arm, rows in records.items()
    }
    comparisons = compare(held_out, edges, final, trace_arm)
    metrics = summarize(held_out, comparisons, final, trace_arm)
    return {"metrics": metrics, "comparisons": comparisons}


class Reporter:
    """Read shared logs and publish snapshots while holding the study lock."""

    def __init__(self, directory, use_wandb, reuse_snapshot=False):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
        self.trace_arm = self.manifest.get("trace_arm", "prompt_a")
        self.expected = set(self.manifest["doc_ids"])
        self.records = {arm: {} for arm in ARMS}
        self.offsets = dict.fromkeys(ARMS, 0)
        self.previous = None
        summary = directory / "summary.json"
        if reuse_snapshot and summary.exists():
            stats = json.loads(summary.read_text())["metrics"]
            self.previous = (
                tuple(stats.get(f"{arm}/completed", 0) for arm in ARMS),
                tuple(stats.get(f"{arm}/exit_status") for arm in ARMS),
            )
        self.use_wandb = use_wandb
        self.run = None

    def update(self):
        statuses = [finished(self.directory, arm) for arm in ARMS]
        for arm, records in self.records.items():
            log = self.directory / arm / "questions.jsonl"
            before = set(records)
            self.offsets[arm] = read_rows(log, records, self.offsets[arm])
            for doc_id in records.keys() - before:
                row = records[doc_id]
                if doc_id not in self.expected or row["arm"] != arm:
                    raise ValueError(f"Unexpected {arm} row for question {doc_id}")
                for step in row["trace"]:
                    step.pop("distributions", None)

        complete = all(rows.keys() == self.expected for rows in self.records.values())
        final = complete and all(status == 0 for status in statuses)
        counts = tuple(len(rows) for rows in self.records.values())
        progress = counts, tuple(statuses)
        if progress != self.previous:
            self.publish(final, counts, statuses)
            self.previous = progress

        if all(status == 0 for status in statuses) and not complete:
            raise RuntimeError("All arms exited but question coverage differs from the manifest")
        return final, statuses

    def publish(self, final, counts, statuses):
        edges = self.manifest["bin_edges"]
        pilot_ids = set(self.manifest.get("pilot_overlap_ids", ()))
        trace_rows = self.records[self.trace_arm]
        cross_checkpoint = self.trace_arm == "full_fusion"
        calibrated = pilot_ids <= trace_rows.keys()
        if cross_checkpoint and pilot_ids and calibrated:
            edges = sorted(set(np.quantile(
                [early_disagreement(trace_rows[doc_id]["trace"]) for doc_id in sorted(pilot_ids)],
                [.25, .5, .75],
            ).tolist()))
        comparisons = compare(self.records, edges, final, self.trace_arm)
        nonpilot = None
        if pilot_ids and (final or cross_checkpoint):
            nonpilot = summarize_nonpilot(self.records, edges, pilot_ids, self.trace_arm, final)
        plot_comparisons = nonpilot["comparisons"] if cross_checkpoint and nonpilot else comparisons
        figures = make_plots(
            plot_comparisons, edges, self.directory, final,
            full_canvas=self.manifest.get("decoding_mode") == "full_canvas",
            trace_arm=self.trace_arm,
        )
        stats = summarize(self.records, comparisons, final, self.trace_arm)
        stats.update({
            f"{arm}/exit_status": status
            for arm, status in zip(ARMS, statuses)
            if status is not None
        })
        summary = {"metrics": stats, "comparisons": comparisons}
        if cross_checkpoint:
            summary.update(trace_arm=self.trace_arm, bin_edges=edges, bins_calibrated=calibrated)
        if final and nonpilot is not None:
            for result in nonpilot["comparisons"].values():
                del result["curves"]
            summary["nonpilot"] = nonpilot
            stats.update({f"nonpilot/{key}": value for key, value in nonpilot["metrics"].items()})
        temporary = self.directory / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(self.directory / "summary.json")
        print(
            f"{self.directory.name}: A={counts[0]} B={counts[1]} "
            f"fusion={counts[2]} of {len(self.expected)}", flush=True,
        )
        if self.use_wandb:
            self.log_wandb(stats, figures)

    def log_wandb(self, stats, figures):
        try:
            import wandb

            if self.run is None:
                run_id = hashlib.sha256(os.fsencode(self.directory)).hexdigest()[:16]
                self.run = wandb.init(
                    project=os.getenv("WANDB_PROJECT", "dllm-ensemble"),
                    entity=os.getenv("WANDB_ENTITY"),
                    group=self.directory.name,
                    name=f"{self.directory.name}-comparison",
                    id=run_id,
                    resume="allow",
                    config=self.manifest,
                    dir=str(self.directory),
                    settings=wandb.Settings(init_timeout=30, finish_timeout=30),
                )
            self.run.log({
                **stats,
                **{name: wandb.Image(str(path)) for name, path in figures.items()},
            })
        except Exception as error:
            warnings.warn(f"W&B unavailable; continuing with local plots: {error}")
            self.close()
            self.use_wandb = False

    def close(self):
        if self.run is not None:
            finish_wandb(self.run)
            self.run = None


def acquire_report_lock(lock):
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class WindowReporter:
    """Compare window arms with the archived A and full-fusion answers."""

    def __init__(self, directory):
        self.directory = directory
        manifest = json.loads((directory / "manifest.json").read_text())
        self.expected = set(manifest["doc_ids"])
        self.intervals = {
            arm: tuple(map(int, bounds.split(":")))
            for arm, bounds in manifest.get("fusion_intervals", {}).items()
        }
        self.arms = tuple(self.intervals) or WINDOW_ARMS
        self.percentages = manifest.get("fusion_interval_percentages", {})
        self.decoding_steps = manifest.get("decoding_steps", 64)
        self.run_arms = (*self.arms, *manifest.get("window_controls", []))
        archive = Path(manifest["window_archive"])
        self.references = {}
        for arm, digest in manifest["window_reference_sha256"].items():
            path = archive / arm / "questions.jsonl"
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Archived {arm} rows changed")
            self.references[arm] = read_rows(path)
        self.records = {arm: {} for arm in self.run_arms}
        self.offsets = dict.fromkeys(self.run_arms, 0)
        self.previous = None

    def close(self):
        pass

    def update(self):
        statuses = [finished(self.directory, arm) for arm in self.run_arms]
        for arm, records in self.records.items():
            before = set(records)
            path = self.directory / arm / "questions.jsonl"
            self.offsets[arm] = read_rows(path, records, self.offsets[arm])
            for doc_id in records.keys() - before:
                row = records[doc_id]
                if (doc_id not in self.expected or row["arm"] != arm
                        or any(other[doc_id]["doc_hash"] != row["doc_hash"]
                               for other in self.references.values())):
                    raise ValueError(f"Unexpected {arm} row for question {doc_id}")
                if arm not in self.arms:
                    continue
                trace = row["trace"]
                if arm in self.intervals:
                    start, stop = self.intervals[arm]
                    active = [start <= step < stop for step in range(self.decoding_steps)]
                else:
                    active = [(step["progress_bin"] == 0) == (arm == "early_fusion") for step in trace]
                if len(trace) != self.decoding_steps or any(
                    step["step"] != i or step["fusion_active"] != active[i]
                    or ("jsd" in step) != step["fusion_active"]
                    for i, step in enumerate(trace)
                ):
                    raise ValueError(f"Unexpected fusion window for {arm} question {doc_id}")
        counts = tuple(map(len, self.records.values()))
        progress = counts, tuple(statuses)
        final = all(status == 0 for status in statuses)
        if final and any(rows.keys() != self.expected for rows in self.records.values()):
            raise ValueError("Window arms exited with incomplete question coverage")
        if progress == self.previous:
            return final, statuses

        summary = {"final": final, "arms": {}, "comparisons": {}}
        all_records = {**self.references, **self.records}
        for arm, rows in all_records.items():
            grades = {
                name: sum(row["grades"][name] for row in rows.values()) / len(rows)
                for name in (FILTER, "strict-match")
            } if rows else {}
            summary["arms"][arm] = {"completed": len(rows), **grades}
            if arm in self.run_arms:
                summary["arms"][arm]["exit_status"] = statuses[self.run_arms.index(arm)]
            if arm in self.arms:
                if arm in self.intervals:
                    summary["arms"][arm]["fusion_interval"] = self.intervals[arm]
                if arm in self.percentages:
                    summary["arms"][arm]["fusion_interval_percent"] = self.percentages[arm]
                summary["arms"][arm]["mean_b_forward_passes"] = (
                    sum(step["fusion_active"] for row in rows.values() for step in row["trace"])
                    / len(rows) if rows else None
                )
        pairs = [(arm, "prompt_a") for arm in self.arms]
        pairs += [("full_fusion", arm) for arm in (*self.arms, "prompt_a")]
        pairs += list(combinations(self.arms, 2))
        for candidate, baseline in pairs:
            left, right = all_records[candidate], all_records[baseline]
            paired_ids = left.keys() & right.keys()
            summary["comparisons"][f"{candidate}_vs_{baseline}"] = {}
            for grade in (FILTER, "strict-match"):
                deltas = [left[i]["grades"][grade] - right[i]["grades"][grade] for i in paired_ids]
                fixes, breaks, n = deltas.count(1), deltas.count(-1), len(deltas)
                summary["comparisons"][f"{candidate}_vs_{baseline}"][grade] = {
                    "n": n, "fixes": fixes, "breaks": breaks,
                    "net_gain": (fixes - breaks) / n if n else None,
                    "net_gain_ci": interval(fixes, breaks, n) if final else None,
                }
        if final:
            self.plot(all_records["prompt_a"])
        temporary = self.directory / "summary.json.tmp"
        temporary.write_text(json.dumps(summary, indent=2) + "\n")
        temporary.replace(self.directory / "summary.json")
        self.previous = progress
        coverage = " ".join(f"{arm}={count}" for arm, count in zip(self.run_arms, counts))
        print(f"{self.directory.name}: {coverage} of {len(self.expected)}", flush=True)
        return final, statuses

    def plot(self, reference):
        fig, axes = plt.subplots(2, len(self.arms), figsize=(5 * len(self.arms), 6),
                                 layout="constrained", sharex=True)
        for col, arm in enumerate(self.arms):
            records = self.records[arm]
            groups = defaultdict(lambda: defaultdict(list))
            counts = defaultdict(int)
            for doc_id, row in records.items():
                delta = row["grades"][FILTER] - reference[doc_id]["grades"][FILTER]
                counts[delta] += 1
                stages = defaultdict(list)
                for step in row["trace"]:
                    if step["fusion_active"]:
                        stages[step["progress_bin"]].append((
                            step["jsd"], step["changes"]["a"]["positions_added"] / step["fusion_commits"],
                        ))
                for stage, values in stages.items():
                    groups[delta][stage].append(np.mean(values, axis=0))
            for delta, label, color in ((1, "Fixed", "#007663"), (-1, "Broken", "#c44539"),
                                        (0, "Unchanged", "#777f87")):
                points = groups[delta]
                if points:
                    xv = [10 * stage + 5 for stage in sorted(points)]
                    ys = np.array([np.mean(points[stage], axis=0) for stage in sorted(points)])
                    for ax, y in zip(axes[:, col], ys.T):
                        ax.plot(xv, y, "o-", color=color, label=f"{label} ({counts[delta]})")
            if arm in self.percentages:
                start, stop = self.percentages[arm]
                title = f"{start:g}–{stop:g}% of decoding"
            elif arm in self.intervals:
                start, stop = self.intervals[arm]
                title = f"Steps {start}–{stop - 1}"
            else:
                title = "Early-only fusion" if arm == "early_fusion" else "Late-only fusion"
            axes[0, col].set_title(title)
            axes[0, col].legend(frameon=False)
            axes[1, col].set(xlabel="Canvas filled before commit (%)", xlim=(0, 100))
        axes[0, 0].set_ylabel("Mean JSD (nats)")
        axes[1, 0].set_ylabel("Share of changed commit positions")
        fig.savefig(self.directory / "window_trajectories.png", dpi=160)
        plt.close(fig)


def study_arms(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["phase"] == "fusion_windows":
        return (*manifest.get("fusion_intervals", WINDOW_ARMS), *manifest.get("window_controls", []))
    return ARMS


def create_reporter(directory, use_wandb, reuse_snapshot=False):
    if study_arms(directory) != ARMS:
        return WindowReporter(directory)
    return Reporter(directory, use_wandb, reuse_snapshot)


def write_exit_status(directory, status):
    temporary = directory / "exit_status.tmp"
    temporary.write_text(f"{status}\n")
    temporary.replace(directory / "exit_status")


def stop_stalled_evaluation(process):
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue
    warnings.warn("Evaluation process did not exit after SIGKILL")


def report_during_job(directory, arm, command, stall_timeout=300):
    """Run an evaluation and keep the reporter tied to the Slurm allocation."""
    use_wandb = os.getenv("TSE_WANDB", "1") != "0"
    print(f"{arm} assigned to {socket.gethostname()}", flush=True)
    arm_dir = directory / arm
    questions = arm_dir / "questions.jsonl"
    arms = study_arms(directory)
    with (directory / "report.lock").open("a") as lock:
        process = subprocess.Popen(command, start_new_session=True)
        reporter = None
        last_progress = time.monotonic()
        size = 0

        def update():
            try:
                reporter.update()
            except Exception as error:
                warnings.warn(f"Study reporting failed; evaluation continues: {error}")

        try:
            while True:
                if reporter is None and acquire_report_lock(lock):
                    reporter = create_reporter(directory, use_wandb, reuse_snapshot=True)
                if reporter is not None:
                    update()
                with suppress(FileNotFoundError):
                    current_size = questions.stat().st_size
                    if current_size > size:
                        size = current_size
                        last_progress = time.monotonic()
                remaining = stall_timeout - (time.monotonic() - last_progress)
                if remaining <= 0 and process.poll() is None:
                    warnings.warn(
                        f"{arm} wrote no question results for {stall_timeout:g} seconds "
                        f"on {socket.gethostname()}. Stopping the stalled evaluation."
                    )
                    stop_stalled_evaluation(process)
                    status = 124
                    break
                try:
                    status = process.wait(timeout=max(0, min(remaining, 30 if reporter else 5)))
                    break
                except subprocess.TimeoutExpired:
                    continue
            if status < 0:
                status = 128 - status
            write_exit_status(arm_dir, status)
            if reporter is None:
                # The last worker allows a bounded handoff from the current reporter.
                deadline = time.monotonic() + 45
                if all(finished(directory, name) is not None for name in arms):
                    while not acquire_report_lock(lock) and time.monotonic() < deadline:
                        time.sleep(1)
                if acquire_report_lock(lock):
                    reporter = create_reporter(directory, use_wandb, reuse_snapshot=True)
            if reporter is not None:
                update()
            return status
        finally:
            if reporter is not None:
                reporter.close()


def watch(directory, use_wandb, once, timeout):
    deadline = time.monotonic() + timeout
    with (directory / "report.lock").open("a") as lock:
        if not acquire_report_lock(lock):
            raise RuntimeError("A study job is already updating the plots")
        arms = study_arms(directory)
        reporter = create_reporter(directory, use_wandb)
        try:
            while True:
                final, statuses = reporter.update()
                if any(status not in (None, 0) for status in statuses):
                    raise RuntimeError(f"Study arm failed: {dict(zip(arms, statuses))}")
                if once or final:
                    return
                if time.monotonic() >= deadline:
                    raise TimeoutError("Observer timed out. Restart watch to continue from local logs.")
                time.sleep(30)
        finally:
            reporter.close()


def finish_wandb(run):
    try:
        run.finish()
    except Exception as error:
        warnings.warn(f"W&B finish failed; local results are available: {error}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("directory", type=Path)
    prep.add_argument("--from-pilot", type=Path)
    prep.add_argument("--include-pilot", action="store_true", help="Rerun all 1,319 questions")
    prep.add_argument("--reuse-baseline", type=Path, help="Archived A scores for the two-checkpoint study")
    prep.add_argument("--smoke", action="store_true", help="Verify the cross-checkpoint study on two questions")
    prep.add_argument("--fusion-windows-from", type=Path, help="Completed full GSM8K study for window ablations")
    prep.add_argument("--equal-budget", action="store_true", help="Prepare four adjacent 25%% fusion windows")
    prep.add_argument("--steps", type=int, help="Override the archived decoding step count for the sweep")
    check = commands.add_parser("check")
    check.add_argument("directory", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("directory", type=Path)
    runner.add_argument("arm")
    runner.add_argument("command_line", nargs=argparse.REMAINDER)
    monitor = commands.add_parser("watch")
    monitor.add_argument("directory", type=Path)
    monitor.add_argument("--wandb", action="store_true")
    monitor.add_argument("--once", action="store_true")
    monitor.add_argument("--timeout-hours", type=float, default=24)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "prepare":
        if args.steps is not None and not args.equal_budget:
            parser.error("--steps requires --equal-budget")
        if args.equal_budget and not args.fusion_windows_from:
            parser.error("--equal-budget requires --fusion-windows-from")
        if args.fusion_windows_from:
            if args.reuse_baseline or args.from_pilot or args.include_pilot or args.smoke:
                parser.error("--fusion-windows-from cannot be combined with other preparation options")
            prepare_windows(directory, args.fusion_windows_from.resolve(), args.equal_budget, args.steps)
        elif args.reuse_baseline:
            if args.from_pilot or args.include_pilot:
                parser.error("The cross-checkpoint study calibrates from its own fusion traces")
            prepare_cross_checkpoint(directory, args.reuse_baseline.resolve(), args.smoke)
        else:
            if args.smoke:
                parser.error("--smoke requires --reuse-baseline")
            pilot = args.from_pilot.resolve() if args.from_pilot else None
            prepare(directory, pilot, include_pilot=args.include_pilot)
    elif args.command == "check":
        check_manifest(directory)
    elif args.command == "run":
        if args.arm not in study_arms(directory):
            parser.error("This arm is not part of the prepared study")
        command = args.command_line
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            parser.error("run requires an evaluation command")
        raise SystemExit(report_during_job(directory, args.arm, command))
    else:
        watch(directory, args.wandb, args.once, args.timeout_hours * 3600)


if __name__ == "__main__":
    main()
