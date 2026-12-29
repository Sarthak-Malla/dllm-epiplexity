# Source from a user-submitted launcher after activating dllm.
# A restart has its own directory even when Slurm reuses the job ID.
record_attempt() {
    run_dir="counterfactual/results/$1/job-${SLURM_JOB_ID:?}-r${SLURM_RESTART_COUNT:-0}"
    python -c 'from counterfactual.analysis.runs import start, Path, sys
start(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))' "$run_dir" "$2" "$3" "$4"
    trap 'record_exit "$?"' EXIT
}

record_exit() {
    python -c 'from counterfactual.analysis.runs import finish, Path, sys
finish(Path(sys.argv[1]), int(sys.argv[2]))' "$run_dir" "$1" || exit 1
    exit "$1"
}
