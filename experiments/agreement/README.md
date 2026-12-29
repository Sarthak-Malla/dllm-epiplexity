# Agreement ensemble: keep what two models agree on

**Status** — Finished. The decision rule failed: LLaDA voting with itself does as well as LLaDA with Dream (entry 004).

## The question

Does a vote that mixes LLaDA and Dream beat a vote of LLaDA with itself, when both use the same number of runs?

Voting already helps on saved GSM8K answers, but LLaDA voting with itself also helps. The claim that two models are needed depends on this comparison.

## Why we moved here

| Method tried | What happened |
|---|---|
| Token fusion (CTCA projection) | GSM8K 887 and 867 of 1,319 against 934 for LLaDA alone. It broke 121 to 144 of the 675 questions both models had right |
| Cross-checking by reconstruction score | Failed its fixed decision rule on all four tasks (job 531938) |
| Agreement on saved GSM8K answers | When LLaDA and Dream agree they are right on 675 of 700 (96.4%). LLaDA agreeing with a second LLaDA run is right on 785 of 842 (93.2%) |

The earlier evidence is in `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/README.md`, entries 005 to 009.

## Method

1. Run the models in a fixed order on a question.
2. Stop as soon as an answer repeats and return it.
3. If nothing repeats within the budget, return the first run's answer.

The rule needs no labels, training or thresholds. It applies where final answers can be compared, such as numbers and expressions. Code would need a comparison of program outputs, which is not built.

## Test design

- Both models run on all 1,319 GSM8K test questions with four prompts. Each prompt shows five of the eight standard examples: 1-5, 3-7, 5-8 plus 1, and 7-8 plus 1-3. Prompt 1 is the original prompt.
- Decoding matches 437570 and 437571: greedy, 256 tokens, 64 steps, block size 16, batch 16.
- **LLaDA only:** LLaDA on prompts 1, 2, 3, 4.
- **Mixed:** LLaDA on prompt 1, Dream on 2, LLaDA on 3, Dream on 4.
- Both votes use the same prompts and the same maximum number of runs. Only the model on prompts 2 and 4 differs. Token fusion is left out because one fusion run uses both models and costs about twice as much.

## Decision rule, fixed on 2026-12-28 before any run

Continue with the mixed ensemble only if both hold at a budget of four runs:

1. Mixed gets more questions right than LLaDA only, exact McNemar p < .05.
2. The gain averaged over all 24 prompt orders has a 95% bootstrap interval above zero.

The three-run budget, Dream-only voting and pairwise agreement are reported as secondary results. If the rule fails, the gain comes from voting and not from having a second model.

**Limits.** The idea came from looking at answers to these same questions, so GSM8K alone is not independent confirmation. A pass must be repeated on MATH500, using the five-example setup. Several earlier runs with other settings also used this test set.

## Commands

The user submits these.

```bash
cd /home/juan.guevara/naruto/dllm-crosscheck
sbatch --job-name=vote-llada scripts/agreement/slurms/gsm8k_votes.slurm.sh llada
sbatch --job-name=vote-dream scripts/agreement/slurms/gsm8k_votes.slurm.sh dream
# Resume a job that ran out of time, skipping finished prompts
sbatch --job-name=vote-resume scripts/agreement/slurms/gsm8k_votes.slurm.sh llada JOB_ID
# After both finish (CPU)
python scripts/agreement/analyze.py .logs/gsm8k_votes/llada-JOB .logs/gsm8k_votes/dream-JOB
```

Earlier single runs took 2.6 hours (LLaDA) and 1.4 hours (Dream), so four runs should take about 10.5 and 6 hours. The limit is 16 hours.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2026-12-28 | Built the four prompt variants, launcher, analysis and tests. Task settings equal those saved in 437570, and prompt 1 matches its saved prompt text. Four CPU tests of the vote and decision passed. The four prompt tests load lm-eval, which the login node kills, so the launcher runs them before generation. The analysis also ran on saved files as a dry run and reproduced 934, 827 and 675 of 700. | User submits both jobs. Results pending. |
| 002 · 2026-12-28 | User submitted 535588 (LLaDA) and 535589 (Dream), started about 13:53. All 8 tests passed on both nodes, including the prompt tests. Generation of prompt 1 began at 13:58. No results yet. | Wait for both, then run the analysis. |
| 003 · 2026-12-28 | At 19:34 Dream had finished prompts 1 to 3 and LLaDA prompts 1 and 2. Prompt 1 reproduced 437570 and 437571 word for word on all 1,319 questions each, so the new runs are comparable. The voting comparison has not been looked at. | Wait for both jobs. |
| 004 · 2026-12-29 | LLaDA 535588 finished at 00:53, so both jobs are complete with 1,319 answers for all eight runs. **The decision rule failed on both parts.** At four runs, mixed gets 1,054 and LLaDA only 1,057 (+55/-58, p=.85). Averaged over all 24 prompt orders the mixed gain is -0.33 points, 95% interval -1.31 to +0.71. At three runs, 1,030 against 1,022 (+49/-41, p=.46), averaged gain -0.23 points (-0.81 to +0.37). Dream only gets 924. Single runs: LLaDA 934, 907, 922, 937 and Dream 827, 821, 815, 818. By the fixed rule, the gain here comes from voting and not from having a second model. | Do not continue mixed voting at this decoding setting. |
| 005 · 2026-12-29 | Exploratory follow-up on the same runs. Against LLaDA prompt 1 alone, LLaDA-only voting is +145/-22 at 164 passes and mixed is +139/-19 at 171. Averaged over prompt pairs, LLaDA and Dream agreeing is right 95.9% but covers 51.6% of questions, while LLaDA agreeing with itself is right 93.3% and covers 61.6%. At least one of the four runs is right on 1,182 questions in both votes. Dream is about 8 points weaker here. One untested reading is that its different errors only make up for its lower accuracy. | Test that reading only where both models are about equally strong. |
