# Can a second diffusion model prevent a premature commitment?

We test whether LLaDA-8B-Instruct (A) can help LLaDA-1.5 (B) solve a problem by changing which token B sees next. B supplies the reference trajectory and finishes every alternative. The first test isolates the contribution of position choice and contextual token value against B's own alternatives.

## Method

Both checkpoints see the same prompt and partially filled sequence. B commits four tokens per step within a 16-token block. Record whether the models disagree on positions, token values at shared positions, both, or neither.

Sample up to one eligible state per quarter of B’s generation. Each experiment starts independently from that state. Keep three of B’s four assignments fixed and defer the disputed position. Compare three ways to fill the fourth slot.

1. **Self-correction** uses B’s highest-ranked eligible alternative and B’s token.
2. **Position transfer** uses A’s highest-ranked eligible alternative and B’s token.
3. **Context transfer** keeps A’s chosen position and uses A’s token there.

B finishes every branch. Comparing 2 with 1 measures position choice. Comparing 3 with 2 isolates contextual value. At the deferred position, measure how much the contextual substitution shifts B’s log odds toward A’s original proposal. This measures influence. Grade the completed answers separately to determine whether it helped.

Report fixes and breaks against the stated control separately for each task. Multiple interventions from the same prompt share a reference trajectory, so estimate uncertainty by resampling prompts.

## Follow a question through the code

| Step | Where to read | Responsibility |
|---|---|---|
| 1 | [Batch launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/diagnostic.sbatch) | Select the job's prompt range and process the two tasks sequentially |
| 2 | [Runner](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/experiments/diagnostic.py) and [models](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/experiments/models.py) | Load the upstream LLaDA classes and checkpoints, predict on shared slots and save outputs |
| 3 | [Task adapters](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/tasks/registry.py) | Select prompts, generation budgets and post-generation grading |
| 4 | [Canvas](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/decoding/canvas.py) and [disagreement](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/decoding/disagreement.py) | Rank positions, identify D0–D3 and build permissible substitutions |
| 5 | [Branches](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/decoding/branches.py) | Generate B's reference, sample up to four independent forks, finish each with B |
| 6 | [Comparisons](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/analysis/compare.py) and [run records](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/analysis/runs.py) | Validate coverage and count changes in outcome per task |

The [original pilot](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/decoding/first.py) intervenes at the first eligible token dispute. Its outputs are a different experiment. Top-level Python and batch filenames remain available for previously issued commands and queued jobs.

## Local checks

Run from the repository root. The first command shows observed attempts without contacting Slurm.

```bash
cd /home/juan.guevara/naruto/dllm-counterfactual
source /apps/local/conda_init.sh
conda activate dllm
python -m counterfactual.analysis.runs
python -m counterfactual.tests.runs
python -m counterfactual.tests.pilot
python -m counterfactual.tests.diagnostic
```

The optional input checks use cached datasets, the installed evaluation harness and archived sibling runs. Use `python -m counterfactual.tests.diagnostic --inputs` and `python -m counterfactual.tasks.humaneval` on this workspace. Job submission belongs to the user.

## Standalone capability comparison

The standalone launcher takes a full paired report as its argument. It runs A on both tasks and reuses the saved B reference. Each prompt must match by task, index, document ID and text hash. The attempt summary records the four joint correctness groups, directional headroom and E02 disagreements and intervention outcomes per group. The whole-answer oracle counts prompts either model solves. It does not bound token-level collaboration.

From the worktree root, use `python -m counterfactual.experiments.standalone REPORT --check` for CPU input validation and `python -m counterfactual.analysis.complement ATTEMPT` to verify a completed attempt.

## Commitment sensitivity

See the [counterfactual methodology](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/METHODOLOGY.md). The landscape launcher draws from both agreement and disagreement states using B-only eligibility. Run `python -m counterfactual.tests.landscape` for CPU fixtures and `python -m counterfactual.analysis.landscape first` or `full` to review completed cohorts.

## Temporary conditioning

The [methodology](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/METHODOLOGY.md) also covers short-lived prompt notes. The exposure modules separate task construction, decoding, execution and paired analysis. From the worktree root, prepare local inputs once with `python -m counterfactual.tasks.exposure --build` and check them with `python -m counterfactual.tasks.exposure`. Run CPU fixtures with `python -m counterfactual.tests.exposure`. The [launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/exposure.sbatch) defaults to the first four questions per task.

## Format and timing controls

The structure modules depend on the local exposure inputs. Prepare the additional MBPP cohort once with `python -m counterfactual.tasks.structure --build`. Check it with `python -m counterfactual.tasks.structure` and run CPU fixtures with `python -m counterfactual.tests.structure`. The [structure launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/structure.sbatch) starts with four prompts per task. The optional CPU command `python -m counterfactual.analysis.arithmetic` locates operators in existing exposure results.

## Cross-model block evaluation

[Block compatibility](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/METHODOLOGY.md) compares an auxiliary scorer with a self-scorer using identical B proposals. The historical diversity audit is `python -m counterfactual.analysis.compatibility`. New runs use `python -m counterfactual.analysis.collaboration first` or `full`.

From the worktree root prepare local data with `python -m counterfactual.tasks.compatibility --build` after preparing the exposure and structure cohorts for exclusions. Omit the build flag to verify the frozen cohort. CPU fixtures run with `python -m counterfactual.tests.compatibility`. The [two-checkpoint launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/compatibility.sbatch) defaults to four prompts per task.

## Dream and LLaDA transfer

Use `python -m counterfactual.experiments.dream --check` to check both tokenizers and the frozen inputs on CPU. The [launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/dream.sbatch) defaults to 16 prompts per task. The receiver generates its own opening, takes one proposal from itself or the other model and resumes. Each intervention starts independently from the native trajectory. Analyze with `python -m counterfactual.analysis.transfer first` or `full`.

## Repeated feedback

The [feedback methodology](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/FEEDBACK.md) specifies the shared input interface, training-only synthetic problems, 12 paired arms and compute accounting. The [two-checkpoint launcher](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/slurm/feedback.sbatch) has fit and evaluation modes. Verify frozen inputs with `python -m counterfactual.tasks.feedback` and run CPU integration fixtures with `python -m counterfactual.tests.response`. The [analysis](/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/analysis/feedback.py) requires the exact fit attempt and verifies every evaluation shard against it.
