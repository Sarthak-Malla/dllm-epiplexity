# Handoff: continue this work from another account

Written on 2027-01-01. In these documents, `/home/juan.guevara/naruto` is the folder on the old account that holds all checkouts. Replace it with your own.

## Where we are

**Question.** Averaging LLaDA with a second diffusion model fixes some answers and breaks about as many. Why, and what works instead?

| Tried | Result | Details |
|---|---|---|
| Voting between finished answers | LLaDA 934 to 1,057 of 1,319 on GSM8K by voting with itself. Adding Dream gives 1,054, so the second model adds nothing | `experiments/referee/README.md`, and `experiments/agreement/README.md` on `crosscheck-ensemble` |
| Conversion test (one model rewrites the other's draft) | Failed its rule on GSM8K. On GSM8K, MATH500, HumanEval and MBPP, a model rewriting its own draft does about as well | `experiments/conversion/README.md`, numbers in `experiments/conversion/results/` |
| Self-repair (a model rewrites its own draft) | Promising but not proven. It was only run on questions where the models disagreed | `experiments/conversion/README.md`, entry 015 |
| **Order experiment: does free writing order explain why averaging fails?** | **Built, no results yet** | `experiments/order_fusion/README.md` |

Older saved runs point against the order idea, so do not write the paper around it before the results are in.

## Next steps

1. Run the order experiment on GSM8K and HumanEval. The decision rule is fixed, so do not change it after seeing results.
2. Supported: run `ARMS="fusion-place fusion-token"` in free order, then confirm on the 659 unused GSM8K questions. Rejected: drop the "unlike autoregressive models" claim and test whether mixing two correct solutions is the cause. Unclear: run `block32`.
3. To claim self-repair, refill all questions and compare with one longer LLaDA run at equal compute.

## Setup

The order experiment needs two checkouts side by side: this branch (`dllm-linear-probe`) and `crosscheck-ensemble`, which holds the model code. From the main repository on the new account:

```bash
git fetch origin
git worktree add ../dllm-linear-probe dllm-linear-probe
git worktree add ../dllm-crosscheck crosscheck-ensemble
```

If the `dllm` Conda environment does not exist there yet, follow Setup in the main `README.md`, including the evaluation part:

```bash
git submodule update --init --recursive
pip install -e .
pip install -e "lm-evaluation-harness[ifeval,math]"
```

The old environment used Python 3.10, torch 2.6.0 (CUDA 12.4), transformers 4.57.0, accelerate 1.11.0 and lm_eval 0.4.9.1 (submodule commit `dca091db`). The models are `GSAI-ML/LLaDA-8B-Instruct` and `GSAI-ML/LLaDA-1.5`, about 15 GiB each. Download them before the jobs if the GPU nodes have no internet access.

Check the setup on the CPU. All 18 tests should pass:

```bash
cd ../dllm-linear-probe
mkdir -p .logs
python -m pytest scripts/tests/test_order_fusion.py -q --noconftest
```

## Run, user only

```bash
pilot=$(LIMIT=16 sbatch --parsable --job-name=order-pilot --time=01:00:00 scripts/order_fusion/slurms/order.slurm.sh gsm8k free)
sbatch --dependency=afterok:$pilot --job-name=order-gsm-left scripts/order_fusion/slurms/order.slurm.sh gsm8k left
sbatch --dependency=afterok:$pilot --job-name=order-gsm-free scripts/order_fusion/slurms/order.slurm.sh gsm8k free
sbatch --dependency=afterok:$pilot --job-name=order-he-left scripts/order_fusion/slurms/order.slurm.sh humaneval left
sbatch --dependency=afterok:$pilot --job-name=order-he-free scripts/order_fusion/slurms/order.slurm.sh humaneval free
```

On another cluster, change the partition, QoS, `--exclude=gpu-32` and the Conda line in `scripts/order_fusion/slurms/order.slurm.sh`.

## Not in Git

- `.logs/` of every checkout: raw answers and job logs. The order experiment does not need them. The conversion and referee scripts do, and they still contain paths of the old account.
- `.cache/math_verify_0.9.0/`: only the MATH500 conversion code needs it.
- Claude's memory and chat history. This file replaces them. Start a new session with: "Read `experiments/HANDOFF.md` and `AGENTS.md`, then continue."

## Things that cost us time

- gpu-32 had a broken GPU on 2026-12-31. The launcher excludes it and checks both GPUs first.
- Never run two jobs with the same task and order at once. They write to the same files.
- Compare fusion only with the single models of the same experiment. Older runs wrote 2 or 4 tokens per step, the order experiment writes 1.
- GSM8K has two scores for the same LLaDA run: 934 by numeric match (used here) and 893 by the harness.
- The corrected claims for the thesis are in `thesis_report/THESIS_REPORT.md` on `crosscheck-ensemble`.
