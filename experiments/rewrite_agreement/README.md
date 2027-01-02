# Rewrite agreement: change an answer only when two rewrites agree

**Status** — Code built and tested on the CPU on 2027-01-02. No job has been submitted. The user decides when to start.

## Question

Averaging the token probabilities of LLaDA and Dream fixes some answers and breaks about as many, because nothing says which change is good. Can a second masked diffusion model supply that signal without mixing probabilities, on any task where two final answers can be compared?

## Method

1. One model (the **author**) writes a full draft alone.
2. Hide every mention of the final answer and a random half of the other words. The author fills the gaps. Then hide a **different** half of the draft, and let the **partner** fill those gaps.
3. Compare the two rewrites with the draft.

| The two rewrites | Decision |
|---|---|
| both return the draft's answer | stop, keep the draft |
| both reach the same other answer | move to the author's rewrite, then check it in the next round |
| anything else | keep the draft and try two new halves |

4. Stop after three rounds.

No labels, training, thresholds or likelihood scores are used. The models never exchange tokens, so their vocabularies need no translation.

## Evidence so far

From the saved conversion runs, on questions where the two drafts disagree, found after the fact. These are the cases where the other model's rewrite changes the answer. `control.py saved` reproduces the table.

| The author's own rewrite | Fixes | Breaks |
|---|---:|---:|
| reaches the same new answer | 123 | 11 |
| goes elsewhere | 65 | 24 |
| keeps the old answer | 48 | 72 |

**What weakens it**

- **The two models did not hide the same text.** Tokens were hidden, and the tokenizers split text differently. Outside GSM8K, 55 to 59% of what one model had hidden was also hidden for the other (chance: 50%). The new code hides whole words, the same for both.
- **Accepting every rewrite by the author gains more on these drafts:** 184 fixes and 52 breaks (net 132), against 123 and 11 (net 112) with the agreement check. Most of these drafts are wrong, which favours accepting everything. Stage 2 uses all questions, where breaking right answers matters more.
- **Earlier comparisons between the other model and the author alone were ties** (`/home/juan.guevara/naruto/dllm-rewrite-agreement/experiments/conversion/README.md`, entries 012, 013 and 017).

## Stage 1: is the second model needed?

Same saved drafts as the conversion test. Both arms start from the author's saved rewrite. The second rewrite hides a new half of the words and is written by the author (**author arm**) or by the other model (**pair arm**). Both arms adopt the same text when they accept, so only the decision can differ.

- Main analysis: the 2,234 drafts with at least four words to choose from. The other 307 are reported separately, because two halves are almost the same there.
- Main measure: right drafts after the decision, pair minus author. Gaps are added per question, because two drafts of one question are not independent. Exact sign-flip test, pooled over the four sets.

**Decision rule, fixed on 2027-01-02 before any run**

| Result | Next |
|---|---|
| Pair clearly better: pooled p < .05 and ahead on at least 3 of 4 sets | The pair is the main method |
| No clear difference | Run stage 2 with both arms, check whether they fix different questions, and claim only that rewriting helps |
| Author clearly better, by the same rule | Drop the second model from this method |

**Power.** Both arms choose among the changes of the author's first rewrite. In the main analysis, 157 of these are fixes and 40 are breaks, so the arms can differ in outcome on at most 197 drafts. If they differ on 60, a 70/30 split is needed for 80% power. "No clear difference" is therefore not proof that they are equal.

**Secondary measure, reported but not used for the decision.** Check quality: the share of right drafts whose answer survives the second rewrite, minus that share for wrong drafts. It uses all drafts, so it is more sensitive. The report gives pair minus author with a 95% interval.

## Stage 1b: proper code baselines

The saved code runs are far below the scores in `/home/juan.guevara/naruto/dllm-rewrite-agreement/examples/`.

| | Saved runs | README, reproduced |
|---|---:|---:|
| HumanEval, Dream / LLaDA | 26.8 / 34.1 | 57.9 / 47.0 |
| MBPP, Dream / LLaDA | 45.8 / 27.4 | 58.2 / 40.0 |

`humaneval_readme` and `mbpp_readme` use the README tasks and settings. Run HumanEval first. Run MBPP only if both HumanEval scores are within 5 points of the README.

## Stage 2: the full method, all questions

Up to three rounds on every question, including those where the models agree, on `gsm8k`, `math500`, `humaneval_readme` and `mbpp_readme`. The author is the stronger single model on that set. This uses known scores and must be stated.

| Compared with | What a win shows |
|---|---|
| The draft | the method improves one model |
| **The author voting with itself over four prompts** | **it beats plain reruns. This is the main baseline: 1,057 on GSM8K, at 164 passes per question** |
| The smallest such vote (three runs or more) that costs at least as many passes as the loop | reported only: the gain at equal compute. Three runs give 1,022 on GSM8K, at 153 passes |
| The author's first rewrite, always accepted | the agreement check is worth its cost |
| The same loop with the author as its own partner | the second model is needed |

**Decision rule, fixed on 2027-01-02 before any run.** Each comparison uses the pooled exact McNemar test and counts as won at p < .05 when also ahead on at least three of the four sets. Go to stage 3 if the pair beats the main baseline, the four-run vote. Every other claim needs its own win. `loop.py pool` prints how many runs each vote had. All four sets need four.

## Stage 3: unused questions

Run once, with nothing changed after stage 2, under the same rule. The files are frozen in `/home/juan.guevara/naruto/dllm-rewrite-agreement/scripts/rewrite/data/`.

| Set | Questions | Note |
|---|---:|---|
| `gsm8k_fresh` | 800 | training questions reserved earlier |
| `mbpp_fresh` | 464 | training and validation split |
| `math_fresh` | 500 | MATH test problems outside MATH500 |
| `bbh` | 540 | 20 from each of the 27 BIG-Bench Hard tasks, a new task type |

The models may have seen the GSM8K and MBPP training questions. That affects every arm. Dream is the author on `bbh`, because its base model scores higher there in the README files.

## Code

| File in `/home/juan.guevara/naruto/dllm-rewrite-agreement/scripts/rewrite/` | Purpose |
|---|---|
| `tasks.py` | Question sets: load, clean, what to hide, matching, grading. A new task needs an entry in `SETS` and, for a new answer type, a branch in `answer_spans` and `judge` |
| `mask.py` | Hides whole words, the same ones for both models |
| `fill.py` | GPU. The decoding loop of `scripts/conversion/refill.py` with the new masks |
| `rules.py` | The decision and the statistical tests |
| `control.py` | Stage 1 |
| `loop.py` | Stages 2 and 3 |
| `generate.py` | GPU. Drafts and votes with lm-eval |
| `freeze.py` | Wrote the stage 3 files |

Tests: `/home/juan.guevara/naruto/dllm-rewrite-agreement/scripts/tests/test_rewrite.py`. Every job runs them before using the GPU. `scripts/conversion/` and `scripts/referee/` come from the `dllm-linear-probe` branch. Two import paths were changed so that they no longer need another checkout. The saved runs are still read from the `.logs` folders of `dllm-epiplexity`, `dllm-crosscheck` and `dllm-linear-probe`.

On another account, copy Math-Verify 0.9.0 to `.cache/math_verify_0.9.0` first. It is not in Git.

## Commands, user-run only

Submitting the same command again resumes a job. Never run two jobs with the same arguments at once.

```bash
cd /home/juan.guevara/naruto/dllm-rewrite-agreement
mkdir -p .logs

# Pilot: 16 disputed GSM8K questions
LIMIT=16 sbatch --job-name=rw-pilot --time=01:00:00 scripts/rewrite/slurms/control.slurm.sh gsm8k

# Stage 1, about 9 to 10 GPU hours in total
sbatch --job-name=rw-gsm --time=04:00:00 scripts/rewrite/slurms/control.slurm.sh gsm8k
sbatch --job-name=rw-math scripts/rewrite/slurms/control.slurm.sh math500
sbatch --job-name=rw-mbpp --time=04:00:00 scripts/rewrite/slurms/control.slurm.sh mbpp
sbatch --job-name=rw-heval --time=04:00:00 scripts/rewrite/slurms/control.slurm.sh humaneval

# Stage 1b
sbatch --job-name=rw-he-dream scripts/rewrite/slurms/generate.slurm.sh humaneval_readme dream
sbatch --job-name=rw-he-llada scripts/rewrite/slurms/generate.slurm.sh humaneval_readme llada
# Only if both scores reproduce. Dream needs 1,024 steps per answer, so it is split in four.
sbatch --job-name=rw-mb-llada scripts/rewrite/slurms/generate.slurm.sh mbpp_readme llada
for i in 1 2 3 4; do sbatch --job-name=rw-mb-dream$i scripts/rewrite/slurms/generate.slurm.sh mbpp_readme dream 1 $i/4; done

# Stage 2: votes of the stronger model (GSM8K votes are already saved), then the loop
sbatch --job-name=rw-vote-math scripts/rewrite/slurms/generate.slurm.sh math500 dream "2 3 4"
sbatch --job-name=rw-vote-he scripts/rewrite/slurms/generate.slurm.sh humaneval_readme dream "2 3 4"
# 12 jobs, up to about 72 GPU hours in total. This is the largest cost of the plan.
for v in 2 3 4; do for i in 1 2 3 4; do sbatch --job-name=rw-vote-mb$v$i scripts/rewrite/slurms/generate.slurm.sh mbpp_readme dream $v $i/4; done; done
for s in gsm8k math500 humaneval_readme mbpp_readme; do sbatch --job-name=rw-loop-$s scripts/rewrite/slurms/loop.slurm.sh $s; done
```

Reports that need no GPU:

```bash
cd /home/juan.guevara/naruto/dllm-rewrite-agreement
export PYTHONPATH=$PWD:$PWD/.cache/math_verify_0.9.0 OPENBLAS_NUM_THREADS=1
# Stage 1 decision, after all four jobs
python scripts/rewrite/control.py pool .logs/rewrite/control
# Score of a finished baseline
python scripts/rewrite/tasks.py humaneval_readme
# Stage 2 decision
python scripts/rewrite/loop.py pool .logs/rewrite/loop/decision.json .logs/rewrite/loop/{gsm8k,math500,humaneval_readme,mbpp_readme}
```

Stage 3 uses `generate.slurm.sh SET llada` and `generate.slurm.sh SET dream` for the drafts, `generate.slurm.sh SET AUTHOR "2 3 4"` for the votes, and then `loop.slurm.sh SET`.

## Limits

- Stages 1 and 2 use questions that were already inspected. Only stage 3 is independent.
- **The GSM8K and MATH500 drafts write 4 and 2 tokens per step and are also below the README scores.** On GSM8K, Dream has 62.7 against 82.0 and LLaDA 70.8 against 74.7 (settings and number of examples differ). Gains there hold for this decoding speed only.
- A gap keeps the length of the text it replaces, except at the end. A rewrite cannot insert a missing step.
- The saved first rewrite of stage 1 hid tokens, not words. Both arms share it.
- On `humaneval_readme`, lm-eval removes helper functions that the asked function does not call. The test of HumanEval/50 needs such a helper, so every answer fails there. The code keeps this, to match the README scores.
- Programs match when they give the same outputs on the prompt's examples. MBPP's examples are also its grading tests, although expected outputs are never used.
- The hiding share (50%), three rounds and the free ending were chosen by hand.
- Free text without a final answer is not covered.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2027-01-02 | Built all stages. The new loading and grading code reproduced the saved scores of all eight runs, and agreed with lm-eval on all 1,328 code drafts. `control.py saved` reproduced the fixes and breaks of the table above on every set. The reports of the earlier conversion test came out the same from this worktree (1,050, 171, 242 and 63 right). Feeding the old rewrites through stage 1 returned 123 fixes and 11 breaks for the pair, as it must. A stand-in model that knows the draft restored it exactly through hiding, placing and decoding. All loop rounds and reports ran on real drafts with stand-in rewrites, and the launchers ran with a stand-in for `srun`. Not tested: real model rewrites with the new masks, GPU memory, and the README generation runs beyond their prompts. | The user starts the pilot when ready. |
| 002 · 2027-01-02 | Found before any run: the MBPP baseline of LLaDA used no examples, but `/home/juan.guevara/naruto/dllm-rewrite-agreement/examples/llada/eval.sh` uses three. Fixed for `mbpp_readme` and `mbpp_fresh`. A new test compares the model options and number of examples with both `eval.sh` files. | The user starts the pilot when ready. |
