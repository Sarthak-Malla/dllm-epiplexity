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
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = ("prompt_a", "prompt_b", "full_fusion")
FILTER = "flexible-extract"
MODEL = "GSAI-ML/LLaDA-8B-Instruct"
ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts/tse/gsm8k_slurm.sh"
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
    directory.mkdir(parents=True)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (directory / "samples.json").write_text(json.dumps({"gsm8k_cot": ids}) + "\n")
    print(f"Prepared {manifest['phase']} at {directory}")


def git_revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def source_hashes():
    files = list((ROOT / "dllm/pipelines/tse").glob("*.py"))
    files += [Path(__file__), ROOT / "dllm/pipelines/__init__.py"]
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
    hashes[str(LAUNCHER.relative_to(ROOT))] = launcher_source_hash(LAUNCHER.read_bytes())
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


def compare(records, edges, final):
    reference = records["prompt_a"]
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


def make_plots(comparisons, edges, directory, final, full_canvas):
    rows = 3 if full_canvas else 2
    traces, trace_axes = plt.subplots(rows, 2, figsize=(10, 3 * rows), layout="constrained")
    outcomes, outcome_axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    phase = "Final" if final else "Live"
    traces.suptitle(f"{phase} disagreement through decoding")
    early = "Early (0–10% filled)" if full_canvas else "First-block"
    outcomes.suptitle(f"{phase} fusion outcomes by {early.lower()} JSD")
    colors = {"Fixed": "#16805a", "Broken": "#bb403a", "Unchanged": "#516479"}
    bounds = [0, *edges, float(np.log(2))]
    labels = [
        f"{lower:.3g}–{upper:.3g}" for lower, upper in zip(bounds, bounds[1:])
    ]
    for index, (baseline, result) in enumerate(comparisons.items()):
        trace_axes[0, index].set_title(f"Fusion vs {baseline} (n={result['n']})")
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
        ax.set(title=f"Fusion vs {baseline}", xlabel=f"{early} JSD (nats)", ylabel="Fraction of questions")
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


def summarize(records, comparisons, final):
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
    steps = [step for row in records["prompt_a"].values() for step in row["trace"]]
    if steps:
        for key in ("jsd", "top32_jsd", "top32_union_mass_a", "top32_union_mass_b"):
            stats[f"trace/{key}"] = float(np.mean([s[key] for s in steps]))
        stats["trace/top32_mean_shortfall"] = stats["trace/jsd"] - stats["trace/top32_jsd"]
        stats["trace/fusion_commit_outside_top32_rate"] = sum(
            step["fusion_commits_outside_top32_union"] for step in steps
        ) / sum(step["fusion_commits"] for step in steps)
    return stats


def summarize_nonpilot(records, edges, pilot_ids):
    held_out = {
        arm: {doc_id: row for doc_id, row in rows.items() if doc_id not in pilot_ids}
        for arm, rows in records.items()
    }
    comparisons = compare(held_out, edges, final=True)
    metrics = summarize(held_out, comparisons, final=True)
    for result in comparisons.values():
        del result["curves"]
    return {"metrics": metrics, "comparisons": comparisons}


class Reporter:
    """Read shared logs and publish snapshots while holding the study lock."""

    def __init__(self, directory, use_wandb, reuse_snapshot=False):
        self.directory = directory
        self.manifest = json.loads((directory / "manifest.json").read_text())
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
        comparisons = compare(self.records, edges, final)
        figures = make_plots(
            comparisons, edges, self.directory, final,
            full_canvas=self.manifest.get("decoding_mode") == "full_canvas",
        )
        stats = summarize(self.records, comparisons, final)
        stats.update({
            f"{arm}/exit_status": status
            for arm, status in zip(ARMS, statuses)
            if status is not None
        })
        summary = {"metrics": stats, "comparisons": comparisons}
        if final and (pilot_ids := self.manifest.get("pilot_overlap_ids")):
            nonpilot = summarize_nonpilot(self.records, edges, set(pilot_ids))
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
                    reporter = Reporter(directory, use_wandb, reuse_snapshot=True)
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
                if all(finished(directory, name) is not None for name in ARMS):
                    while not acquire_report_lock(lock) and time.monotonic() < deadline:
                        time.sleep(1)
                if acquire_report_lock(lock):
                    reporter = Reporter(directory, use_wandb, reuse_snapshot=True)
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
        reporter = Reporter(directory, use_wandb)
        try:
            while True:
                final, statuses = reporter.update()
                if any(status not in (None, 0) for status in statuses):
                    raise RuntimeError(f"Study arm failed: {dict(zip(ARMS, statuses))}")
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
    check = commands.add_parser("check")
    check.add_argument("directory", type=Path)
    runner = commands.add_parser("run")
    runner.add_argument("directory", type=Path)
    runner.add_argument("arm", choices=ARMS)
    runner.add_argument("command_line", nargs=argparse.REMAINDER)
    monitor = commands.add_parser("watch")
    monitor.add_argument("directory", type=Path)
    monitor.add_argument("--wandb", action="store_true")
    monitor.add_argument("--once", action="store_true")
    monitor.add_argument("--timeout-hours", type=float, default=24)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.command == "prepare":
        pilot = args.from_pilot.resolve() if args.from_pilot else None
        prepare(directory, pilot, include_pilot=args.include_pilot)
    elif args.command == "check":
        check_manifest(directory)
    elif args.command == "run":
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
