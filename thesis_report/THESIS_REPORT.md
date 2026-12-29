# Trajectory-Space Soft Ensembling: the complete project report

Prepared on 29 December 2026 for the pre-defense. It covers all 91 of your commits (10 May to 18 December), 12 remote branches, 6 worktrees, every saved result I could read, and the work up to 29 December that was committed on that day (Appendix A).

**If you only have 20 minutes, read Parts 1 and 2.** Then use Part 7 for the slides and Part 8 for questions.

| Part | Content |
|---|---|
| 1 | The thesis in short: what you found and what it means |
| 2 | What to fix before you present |
| 3 | Background and how to read the numbers |
| 4 | The timeline, then six chapters in chronological order |
| 5 | Results by benchmark |
| 6 | What worked, what did not, why, and what we are doing about it |
| 7 | The presentation |
| 8 | Committee questions and answers |
| 9 | Related work and where you stand |
| Appendices | Commit index, figure catalogue, open problems |

---

# Part 1. The thesis in short

## 1.1 The story

A masked diffusion language model writes by filling blanks in any order, many per step, and never revises them. You asked whether two such models can write one answer together by averaging their probabilities at every step.

You first tried to make one model choose its blanks better (May to September). That showed that several rules on one model share the same mistakes, so you moved to several models. You built TSE, which averages two models step by step, and CTCA, which makes this possible when the models split text into different tokens (LLaDA and Dream). Then you tested it on four benchmarks, removed the tokenizer problem to find the mechanism, ran controlled interventions, and finally tested other ways to use a second model.

**The answer is no for plain averaging, and you can explain why.** That is a real result, and it is defensible.

## 1.2 The eight findings, strongest first

### Finding 1. Averaging does not reliably beat the better of the two models

Fixes are questions the better single model got wrong and fusion got right. Breaks are the reverse.

| Benchmark and setting | Better single model | Fusion | Fixes / breaks | p |
|---|---:|---:|---|---:|
| **Same tokenizer** (LLaDA-8B + LLaDA-1.5) | | | | |
| GSM8K, one 256-token block | 720 | 736 of 1,319 | +84 / −68 | .22 |
| GSM8K, 16-token blocks | 933 | 931 of 1,319 | +120 / −122 | .95 |
| HumanEval | 43 | 45 of 164 | +12 / −10 | .83 |
| IFEval | 247 | 226 of 541 | +26 / −47 | **.019, worse** |
| **Different tokenizers** (LLaDA + Dream, best projection run) | | | | |
| GSM8K, 64 steps | 893 | 872 of 1,319 | +189 / −210 | .32 |
| GSM8K, 256 steps | 1,089 | 1,009 of 1,319 | not paired | **about .0001, worse** |
| HumanEval, early stop fixed in both | 56 | 55 of 164 | +13 / −14 | 1.0 |
| MATH500, Dream with five examples | 164 | 162 of 500 | +58 / −56 | .93 |
| MBPP | 229 | 187 of 500 | +39 / −81 | **.0002, worse** |

![Fixes and breaks](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/fixes_and_breaks_all.png)

The IFEval answers were cut very short, so treat that row with care (section P4.4, D14).

Say "no reliable gain", not "proved useless". With these sample sizes, a true gain of 1 to 3 points could be missed.

### Finding 2. Fusion works through *where* it writes, not *what* it writes

This is your best scientific result, and it answers your own first research question. Your report separates **Selection Space** (which blank to fill) from **Value Space** (which token to write). You then tested each one alone:

| What uses the averaged probabilities | Correct of 1,319 | Fixes / breaks |
|---|---:|---|
| Both (full fusion) | 724 | +82 / −78 |
| Position only | 722 | +79 / −77 |
| Token only | 715 | +6 / −11 |

![Position against token](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/position_vs_token.png)

Position alone reproduces almost the whole effect. Token averaging changes only 17 answers. Three other results agree:

- In a causal replay, moving **one** commitment at the first step changed a correct $400 into a wrong $375.
- When LLaDA and LLaDA-1.5 see the same half-written answer, 80% of their disagreements are about position only.
- A frozen LLaDA + Dream rule that used the average only for positions scored 551 of 768, against 575 for LLaDA alone.

*Limit:* the clean split was run on one pair (two prompts of one model) with one large block.

### Finding 3. Fusion breaks answers that both models already had right

| Experiment | Both models right alone | Fusion got wrong |
|---|---:|---:|
| Two LLaDA models, GSM8K, 16-token blocks | 771 | 70 (9%) |
| LLaDA + Dream, 768 questions | 454 | 85 (19%) |
| LLaDA + Dream, GSM8K, Dream-led | 675 | 121 (18%) |
| LLaDA + Dream, GSM8K, LLaDA-led | 675 | 144 (21%) |

The first two rows use the harness score, or the saved grades of that run. The last two use numeric match (section 3.3 explains the difference). With the harness score they are 119 and 151 of 644, so the picture is the same.

On the 768 questions, sampling Dream twice lost only 36. So fusion does more than twice the damage of ordinary randomness. The likely reason: the two models agree on the answer but not on the wording. Among 1,319 GSM8K answers, LLaDA and Dream never wrote the same text once. Mixing two different correct solutions word by word can produce a wrong one.

### Finding 4. The two headline gains have other explanations

**HumanEval, "+9.15 points".** LLaDA was stopping too early: 108 of 164 answers were under 50 characters. Preventing that, with no second model, raises LLaDA from 30 to **56**. Fusion scored 59 without the fix and 55 with it. Your own control run (466207) finished on 8 December.

![HumanEval with and without the stop fix](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/humaneval_suppression.png)

**MATH500, "+4.2 / +9.6 points".** Dream was not reasoning. It wrote fewer than 40 characters on 444 of 500 questions. With five worked examples, Dream alone scores 164, equal to fusion's 162.

*What survives on MATH500:* fusion clearly beats **LLaDA** alone (162 against 99, +93 / −30, p about 1e-8), and this is not explained by empty answers. It is the best remaining positive result for fusion.

### Finding 5. Part of the CTCA loss may come from a defect that can be fixed

CTCA translates one model's vocabulary into the other's. It skips special tokens when looking for exact matches, so each model's **"end of answer" marker is translated into an ordinary word by similarity**:

| Marker | Becomes | Weight in the saved table |
|---|---|---:|
| LLaDA `<\|eot_id\|>` | " Iterate" | .90 |
| Dream `<\|endoftext\|>` | "。\\" | .68 |

![End-marker leak](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/end_token_leak.png)

In the Dream-led runs shown, up to 36% of the answers contain the leaked word, for example `The final answer is \boxed{18}. Iterate`. Dream alone never wrote " Iterate" in the runs I checked, and LLaDA alone never wrote the Chinese punctuation. LLaDA does use the word "Iterate" in some code comments, so the few cases in Dream-led code runs may be normal. In the saved traces, when a model is 99.9% sure the answer is over, the fused probability is only 50%. You had listed this as a "possible defect" on 27 December. I confirmed it from the saved projection tables, the traces and the outputs.

**Do not promise that the fix will rescue fusion.** The LLaDA-led GSM8K run at 256 steps has only 3 such answers and still trails. Two of your own variants, the union method and SA-CTCA, already treat end markers correctly, and neither beats LLaDA (816 against 893, and 84 against 94 of 128). The same-tokenizer study has no projection at all and shows no gain either.

### Finding 6. How carefully one model decodes matters more than fusion

| Change, same model or models | Effect |
|---|---|
| GSM8K, one 256-token block → 16-token blocks | +14 to +17 points for every arm at 64 steps, +10 to +11 for CTCA at 256 steps |
| 4 → 2 tokens per step, LLaDA-1.5 | +9 to +20 points on four tasks (90 to 96 questions each) |
| Best fusion run per benchmark against the better member | between −8.4 and +1.2 points, setting aside the two gains in Finding 4 |

So a two-model method must be compared with **one model given the same number of passes**. That is a harder baseline than the usual one, and it is the first thing a careful examiner will ask about.

### Finding 7. Agreement between finished answers works, but the second model is not what makes it work

When LLaDA and Dream give the same GSM8K answer, they are right on **675 of 700 (96.4%, numeric match)**. Voting over up to four runs raises LLaDA from 934 to 1,057. But LLaDA voting *with itself* gives 1,057, and LLaDA voting with Dream gives 1,054. You fixed the rule for this test before running it.

![Voting](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/voting_gsm8k.png)

### Finding 8. The models do know different things

| Task | Better single model | At least one model right |
|---|---:|---:|
| GSM8K, 64 steps | 893 | 1,076 of 1,319 |
| GSM8K, two LLaDA models | 933 | 1,071 of 1,319 |
| MATH500, five examples | 164 | 205 of 500 |
| MBPP | 229 | 258 of 500 |
| HumanEval, stop fixed | 56 | 68 of 164 |

This is the room for improvement. It is an upper limit, not a promise: part of any such gap is chance, because running one model twice also creates one.

## 1.3 What you can safely claim

1. **A working method** for fusing two diffusion models with different tokenizers at every step, with a known defect and a known fix.
2. **To my knowledge, the first systematic study of token-probability fusion for diffusion language models**, including different tokenizers. I searched and found no other. Say "to our knowledge".
3. **A mechanism:** fusion acts through commitment order (Finding 2).
4. **A reason for failure:** it breaks shared successes (Finding 3).
5. **Averaging is a safe choice only when you do not know which model is weaker.** It beat the weaker member in several settings: +116 / −73 (p = .002) against the weaker prompt, +101 / −70 (p = .02) against LLaDA-1.5, +231 / −186 (p = .03) against Dream on GSM8K, and MATH500 against LLaDA.
6. **An evaluation practice:** paired fixes and breaks, a same-model control and equal passes. Without these you would have reported three gains that were not there.

## 1.4 The sentence to memorize

> "Two diffusion models know different things, but averaging them word by word passes on mistakes as easily as insights, because it changes the order in which the answer is written. So the second model should test answers, not co-write them. That is what I am running now."

---

# Part 2. What to fix before you present

## 2.1 Claims in the submitted abstract and report

The abstract is in `/home/juan.guevara/naruto/dllm-crosscheck/ctca_report.tex`.

| Claim | Status | Why |
|---|---|---|
| "improves on the strongest standalone by 9.15 percentage points on HumanEval" | **Withdraw** | The strongest standalone is LLaDA with its early stop fixed: 56 against fusion's 59 (p = .73) or 55 with the same fix (p = 1.0) |
| "by 4.2 points on MATH500 using corrected exact match (9.6 with Math-Verify)" | **Withdraw as a gain over the strongest model** | The 4.2 has p = .089. Dream was not reasoning. With five examples it equals fusion |
| "On GSM8K, it trails the strongest standalone by 1.59 points" | **True, but incomplete** | At 256 steps it trails Dream by 6.1 points |
| "Under matched local decoding budgets" | **Reword** | Steps are matched. Model passes are not: fusion uses twice as many |
| "an arbitrary ensemble of M ≥ 2 dLLMs" | **Reword** | Every experiment uses two models. The sampler is written for two |
| "strictly maintaining global noise schedules" | Fine | Fusion keeps the scheduled number of commitments per step |
| Contribution 3: "three data-driven" weighting schemes | **Reword** | Entropy and margin weighting are coded, but no benchmark score exists for either. Loss-calibration profiling is described but not implemented. Every result uses equal weights |
| Margin weights as a ratio (formula in the text) | **Fix** | The code uses a softmax of the margins |
| MBPP | **Add it** | The runs finished on 10 December and are clearly negative. Leaving them out would look like selection |
| GSM8K at 256 steps | **Add it** | Same reason |
| Two rows for the union method | **Merge** | They are one experiment run twice: all 1,319 questions match on score, length and answer |

All scores in the tables of the report are arithmetically correct. The problems are in the interpretation and in what was left out.

## 2.2 A replacement abstract you can defend

> Discrete diffusion language models generate text by filling masked positions over many steps. We ask whether two such models can be combined while they decode. We propose Trajectory-Space Soft Ensembling (TSE), which averages the models' token distributions at every step while keeping the commitment schedule, and Cross-Tokenizer Canvas Alignment (CTCA), which extends this to models with different tokenizers. We evaluate two-model ensembles on GSM8K, MATH500, HumanEval, MBPP and IFEval, using paired comparisons with each member. Averaging often improves on the weaker member but does not reliably beat the stronger one. Separating Selection Space (where to write) from Value Space (what to write) explains why: fusing only positions reproduces nearly the full effect, while fusing only tokens changes 17 of 1,319 answers. Fusion mainly reorders commitments, which repairs and breaks similar numbers of answers, including 9 to 21% of those that both models solve alone. Agreement between complete answers is a stronger signal, yet at equal numbers of runs a vote across models does not beat a vote within one model. These results show when distribution fusion is not worth its cost and motivate using a second model to test answers rather than to write them.

**The title.** "Generalized Multi-Model" promises more than two models. If you may still change it, a subtitle such as *"When Does Distribution Fusion Help Diffusion Language Models?"* fits the evidence better. If you cannot, say in the first minute that the formulation is general and the experiments use pairs.

## 2.3 Your research questions, answered

| Research question in the report | Honest answer |
|---|---|
| **RQ1.** How can we separate value-space blending from selection-space gating? | Done, and it gave the main finding. The effect lives in Selection Space |
| **RQ2.** How can we align models with different tokenizers and lengths? | CTCA does it in practice, at 2.1 to 3.9 times the run time of one model. Its end-marker handling is defective |
| **RQ3.** Can a consensus signal (Jensen-Shannon divergence) stop premature commitments? | Not as tested. It does not predict which questions fusion fixes (AUC .59 and .45). Ranking by it lowered the Dream-led score from 197 to 174 of 300 (p = .025). As a mild penalty it changed only 0.12% of steps, so that version was not really tested |

## 2.4 Back up your work

On 29 December all uncommitted work was committed, on the branch of each worktree. Appendix A lists the commits.

**The commits are still only on this disk.** Nothing was pushed. Push each branch to your private remote, or copy the folders, to have a second copy.

These files are not in git, because git ignores them:

| What | Size | Why it is ignored |
|---|---|---|
| `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/plan` and `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research` | under 1 MB | The project rules say to keep plans and findings local |
| `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/results` | 74 MB | Generated results |
| `/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/analysis/build` | 6 small scripts | Caught by the general `build/` rule |
| `.logs` in every worktree | 12 GB in dllm-epiplexity, 4.3 GB in dllm-linear-probe, under 1 GB elsewhere | Generated logs and results |

Copy at least the first three, and every `results*.json`, `samples*.jsonl` and `report*.json` from the `.logs` folders, to a second place.

---

# Part 3. Background and how to read the numbers

## 3.1 The models and tasks

| Name | What it is |
|---|---|
| LLaDA | `GSAI-ML/LLaDA-8B-Instruct`, a masked diffusion model. Main model of the thesis |
| LLaDA-1.5 | A later version of LLaDA with the same tokenizer |
| Dream | `Dream-org/Dream-v0-Instruct-7B`, a different family with a different tokenizer |

| Task | Questions | What it tests |
|---|---:|---|
| GSM8K | 1,319 | School math with a number as the answer |
| MATH500 | 500 | Harder math |
| HumanEval | 164 | Write a Python function, checked by tests |
| MBPP | 500 | Short Python programs, checked by tests |
| IFEval | 541 | Follow formatting instructions |

## 3.2 Words used in this report

| Word | Meaning |
|---|---|
| Canvas | The half-written answer: some tokens filled, the rest masked |
| Commit | Fill a blank for good |
| Step, pass | One run of a network over the canvas. Passes are the unit of cost |
| Block | The canvas is filled block by block from left to right. Inside a block the order is free |
| 256/64/16 | 256 new tokens, 64 steps, blocks of 16. So 4 tokens per step |
| Master, led | In CTCA one model owns the canvas. "LLaDA-led" means LLaDA is the master |
| Early-stop fix (suppression) | Blanks where LLaDA wants to write an end marker are filled last. This keeps it from ending the answer at the start |
| Fix / break | Wrong before and right after / right before and wrong after |
| p | Exact McNemar test on fixes and breaks. If a change did nothing, they would split like coin tosses. Below .05 is the usual bar |
| Oracle | A cheat that knows the right answer. It shows the ceiling |

## 3.3 Two GSM8K scorers. Always say which one

The same outputs get different scores:

| Run | Harness "flexible-extract" | Numeric match |
|---|---:|---:|
| LLaDA, 64 steps | 893 | 934 |
| Dream, 64 steps | 827 | 827 |
| Fusion, Dream-led | 872 | 887 |
| Fusion, LLaDA-led | 833 | 867 |

Numeric match counts 18 and 18.00 as equal. Phases 1 to 4 use the harness score. Phase 6 uses numeric match. Both lead to the same conclusions, but the numbers must not be mixed in one table.

## 3.4 One model, many baselines

You will be asked why LLaDA scores 37%, 55%, 69% and 78% on GSM8K in different places. The answer is mostly the number of tokens written per step:

| Tokens per step | Setting | LLaDA |
|---:|---|---:|
| 8 | 512 tokens, 64 steps, block 64 | 36.9% |
| 4 | 256 tokens, 64 steps, **one block** | 54.6% |
| 4 | 256 tokens, 64 steps, block 16 | 67.7% (68.9% with "Solve step by step.") |
| 1 | 256 tokens, 256 steps, block 16, no examples | 78.2% |

**Rule for your slides: never show a score without its setting.**

## 3.5 Where the numbers come from

| Tag | Meaning |
|---|---|
| [V] | Recomputed from the saved answers, or read directly from a result file |
| [J] | Read from a saved summary file |
| [W] | Only the total in Weights & Biases. No per-question answers could be read, so no paired test is possible |
| [C] | Read from code or configuration |
| [D] | Stated in your own notes. Not checked again |
| [I] | An inference or an extra calculation made for this report, not something you wrote |

Section numbers that start with P belong to a phase chapter: P3.4 is section 4 of Phase 3.

"I" and "my" in the chapters refer to this review, not to you. In the sample answers of Part 8, "I" is you. I recomputed the headline counts of Phases 3, 4 and 6 and the 768-question test from the saved answers. No p-value in this report is corrected for the number of tests, unless it says so.

The W&B totals are saved in `/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/evidence/`.

---

# Part 4. The work in chronological order

| Phase | Dates | Question | Answer | What it led to |
|---|---|---|---|---|
| 1 | 10 May to 24 Sep | Which blank should one model fill first? | Small, confident commitments help. Attention and lookahead add little. Three rules on one model share their mistakes | Use different models |
| 2 | 25 Sep to 24 Nov | Can two models share one canvas, even with different tokenizers? | Yes, after two serious bugs were fixed. No gain over the better model | A cleaner projection and full benchmarks |
| 3 | 24 Nov to 27 Dec | Does it help on full benchmarks? | Not over the better model. Two apparent gains had other causes | Remove the tokenizer problem |
| 4 | 8 to 17 Dec | With one shared tokenizer, does averaging help, and how does it act? | No gain. It acts through commitment order | Test cause and effect directly |
| 5 | 17 to 22 Dec | Does the second model bring information or only a disturbance? | Mostly a disturbance. It helps when it is right and hurts when it is wrong | Find a signal for when to listen |
| 6 | 24 to 29 Dec | Where is that signal? | In agreement between finished answers. One model voting with itself does as well | The conversion test, now queued |

Phases 3 and 4 overlap in time because they ran in parallel worktrees.

---

## Phase 1. Which blank should be filled first? (10 May to 24 September)

**Branches.** main, dllm-epiplexity-denoising-path, path-selection-algo, redo/path-selection-ensemble, hypothesis/reversal-failures, good/corrected-seed-attention, experiment/ensemble. In this phase only, **[V]** also means "read from a result file committed in git", and most numbers are W&B totals **[W id]**.

### P1.1 The phase in one page

**Question.** A masked diffusion language model fills many blanks at each step. *Which blanks should it fill first?* Can a smarter choice make the same model more accurate?

**Path of ideas**

1. **May.** Use "epiplexity" (how much a model learns from data) to choose the noise schedule in fine-tuning. Two adapters duel. No duel result was ever recorded.
2. **June.** Move epiplexity from training to decoding: try several sets of blanks, look one step ahead, keep the set that lowers uncertainty most.
3. **Late August to mid September.** Re-implement cleanly, add attention-based proposals ("commit the token that others depend on"), and run about 20 full GSM8K evaluations plus many small ones.
4. **18 to 24 September.** Stop designing one perfect rule. Let three simple rules vote on positions inside one model. This is the direct ancestor of the multi-model ensemble (TSE).

**What the measurements say** (LLaDA-8B-Instruct, GSM8K test, n = 1319, 5-shot, 256 tokens, block 64, flexible match)

| Method | Correct | Accuracy | Forward passes per question | Source |
|---|---:|---:|---:|---|
| Native confidence decoding ("greedy") | 909 | **68.92%** | 64 | [W 5tiyijmh] |
| Attention proposals, fixed 4 tokens, entropy lookahead | 671 | **50.87%** | about 308 [C] | [W lp3ndut2] |
| Attention proposals, entropy budget 2, cap 4, entropy lookahead | 939 | 71.19% | about 404 (measured on docs 0–99) | [W jdm2leax] |
| Same proposals, no lookahead, pick most confident | 921 | 69.83% | about 116 (measured on docs 0–99) | [W f0a583ds] |
| **Corrected seed, no lookahead, pick most confident (N=4)** | 1036 | **78.54%** | **not logged**; about 144 [I] | [W ye5zuxbf] |
| Unanimous vote of 3 rules | 959 | 72.71% | 128.0 | [W eva8230l] |
| Majority vote of 3 rules | 870 | 65.96% | 97.6 | [W 233hlaif] |
| *Native decoding, 1 token per step (0-shot, block 16, run 10 Dec)* | 1032 | *78.24%* | 256 [C] | [W c7jdn52s] |

**Five conclusions to carry into the defense**

1. **Lookahead was expensive and bought little.** +2.27 pp over native decoding (p = 0.20, not significant) for about 6 times the forward passes.
2. **The first attention rule was harmful.** At 4 tokens per step it lost 18 pp to native decoding, while using about 5 times the compute.
3. **78.54% is a real measured score, but it is not proof that attention helps.** It beats 64-pass native decoding by 9.6 pp. However, it uses more passes, and native LLaDA reaches 78.24% simply by committing one token per pass. Section P1.10 explains this in full.
4. **The strongest effect in the whole phase is "commit fewer, more confident tokens per pass".** Everything that scored well did this.
5. **Voting between three rules of the *same* model gives little diversity.** The rules agree on most positions. That motivates voting between *different models*, which is the thesis.

---

### P1.2 Background needed to explain this phase

**Masked diffusion decoding (MDLM sampler) [C].** Start from an answer made only of `[MASK]`. Split it into blocks, left to right. At each step: one forward pass predicts a distribution for every blank, take the top token `x0[i] = argmax p_i`, and commit the `k` positions with the highest confidence `c[i] = p_i(x0[i])`. The codebase calls this `greedy` or `remasking=low_confidence`. Committed tokens are never revised.

- `num_blocks = ceil(max_new_tokens / block_size)`, `steps_per_block = ceil(steps / num_blocks)`.
- **Tokens per pass = max_new_tokens / steps.** This one number controls most of the accuracy (see P1.2.1).

**Epiplexity** ("From Entropy to Epiplexity", Finzi et al. 2026, arXiv 2601.03220, cited in your docs): the structure in data that a *bounded* learner can still learn, as opposed to raw entropy, which also counts noise. Practical proxy used here: loss before minus loss after a learning step.

#### P1.2.1 The effect that explains most of this phase: tokens per pass

Native LLaDA-8B-Instruct, no special method. **Prompts and block sizes differ between rows, so read this as a trend, not as a controlled curve.**

| Tokens per pass | Setting | Accuracy | n | Source |
|---:|---|---:|---:|---|
| 8 | 512 tokens, 64 steps, block 64, 5-shot | 36.85% | 1319 | [V] `042698e:eval_results/greedy/gsm8k/GSAI-ML__LLaDA-8B-Instruct/results_2026-06-01T00-24-24.030934.json` |
| 4 | 256 tokens, 64 steps, block 64, 5-shot | 68.92% | 1319 | [W 5tiyijmh] |
| 1 | 256 tokens, 256 steps, block 16, 0-shot | 78.24% | 1319 | [W c7jdn52s] (later phase) |

The later counterfactual study found the same thing under controlled conditions: halving the tokens per step raised LLaDA-1.5 from 72 to 81 of 96 on GSM8K (Phase 5, experiment E09i).

**Rule for reading every table below: a method that uses more passes must be compared with native decoding at the *same* number of passes.** That comparison was never run in Phase 1.

---

### P1.3 Commit map

Exactly 24 commits exist in this date range (`git log --all --since=2026-05-01 --until=2026-09-25`), all by you. There are four separate lines of work, each restarted from upstream `ca17675`.

| Line | Commits | Branch | Theme |
|---|---|---|---|
| i | 6985b23, f1bd0af | origin/main | Epiplexity duel in fine-tuning |
| ii | 042698e, b6da3c4, efee690, bac5e46, ab4263e | origin/dllm-epiplexity-denoising-path (at efee690), origin/path-selection-algo (at ab4263e) | Epiplexity at decoding time |
| iii | 6cd90e5, dbb3be0, 70f114b, 6cda6a2, df11039, 0050d45, 64a337f, 3161c5f, 0ff2235, f8e2ea7, 793459d, then a fork: f911c48 + 7f90766, and 5416306 | origin/redo/path-selection-ensemble, origin/hypothesis/reversal-failures, origin/good/corrected-seed-attention | Clean re-run and attention-guided selection |
| iv | a8ca4d8, de17d9b, 10a8fdd | origin/experiment/ensemble | Voting on positions |

**Bookkeeping commits (no science)**

- `df11039` is identical to `6985b23`; `0050d45` equals `f1bd0af` except for a `.gitignore` context line (checked with `git range-diff`). They are rebased duplicates.
- `64a337f` is titled "Merge origin/redo/path-selection-ensemble" but has one parent and only fixes a `.gitignore` typo (`*$py.classs`).
- `6cda6a2` "Pivot: We try attention correlation" only adds `/research_ideas` and `IDEA_STOCKPILE.md` to `.gitignore`. It marks the pivot to attention. The idea notes themselves are untracked and not available.
- `a8ca4d8` "workspace setup": `.gitignore` and an editor workspace file.

**W&B run dates against commits.** Runs usually precede the commit that contains their code by a few days: P6–P8 ran 3–4 Sept (`0ff2235`, 4 Sept); ablations 1–5 ran 4–9 Sept (`f8e2ea7`, 9 Sept); training-free suite 12–13 Sept (`f911c48`, 15 Sept); corrected-seed runs 15–17 Sept (`5416306`, 17 Sept); voting runs 18–19 Sept (`de17d9b`, 20 Sept).

---

### P1.4 May: the epiplexity duel in fine-tuning

#### P1.4.1 `6985b23` (2026-05-10) "use epiplexity with noise distro model duel for tulu3 sft"

- **Objective.** Learn the noise schedule during fine-tuning instead of fixing it.
- **Why** [D: `epiplexity/docs/epiplexity_report.md`]. With few blanks the task is too easy, with many it is too hard. The best noise level should be the one where the model learns most, i.e. where the loss drops most.
- **Method [C].** LLaDA-8B-Base with two LoRA adapters (r=16, alpha=32, `q_proj`/`v_proj`, dropout 0.05), AdamW 2e-5, Tulu-3 SFT mixture (10,000 train / 1,000 test), one epoch, batch 4 (2 in the Slurm script).
  - Adapter A samples noise time `t ~ Uniform`. Adapter B samples `t = sigmoid(1.5 * N(0,1))`.
  - Each step: `delta = loss_before - loss_after` on the same batch. Higher delta wins, and the winner's weights overwrite the loser's.
- **Planned evaluation:** HumanEval, MBPP, GPQA, GSM8K, Minerva Math, MMLU-Pro.
- **Also included:** a third-party example notebook (Chris Martinez, DeepMind Alchemy, A2C with an epiplexity duel). Outputs are empty. It is the inspiration, not your result.
- **Result: none recorded**, neither in the repo nor in W&B.

**Weak points in the design [I, from code].** The committee may find these, so it is better to say them first.
- `loss_before` and `loss_after` each draw *new* random masks and noise levels, and dropout is on. At learning rate 2e-5 the difference is mostly random noise.
- A and B are scored under *different* noise distributions, so their losses are not on the same scale.
- Weights are copied to the loser but optimizer states are not.

#### P1.4.2 `f1bd0af` (2026-05-17) "Add multiple experiments to check if duel is correct"

Three controls were added because the per-step signal looked doubtful (motivation is inference; the title says "check if duel is correct"):

1. **Accumulated duel.** Sum delta over 50 steps before choosing.
2. **Validation duel.** Every 50 steps choose the adapter with the lower validation loss. Each adapter is still scored under its own noise distribution, so this stays biased [I].
3. **"Oracle upper bound."** Ordinary LoRA fine-tuning (10,000 examples, 5 epochs, 4-bit, batch 1, accumulation 2). It is a reference run, not an oracle, and it is not matched to the duel (5 epochs against 1) [I].

**Result [W], only for control 3** (all five runs named `epiplexity-oracle-upper-bound`, 17 May):

| Run | State | Step | Epoch | Validation NLL | Validation loss |
|---|---|---:|---:|---:|---:|
| 1rrg6qnp | crashed | 10 | 0.002 | 0.9827 | 1.2803 |
| sk713f91 | crashed | 910 | 0.19 | 0.9835 | 1.2840 |
| 2enbe2l9 | **finished** | 23,670 | 5 | **0.9848** | 1.2919 |
| qiks1gbi, j8n82uj3 | crashed | 5 | 0.001 | not logged | not logged |

- **Finding [I].** Five epochs of plain fine-tuning did not lower validation NLL (0.983 to 0.985). If the plain reference shows no learning on held-out data, a "learning progress" signal at this scale has almost nothing to measure. The runs differ slightly in configuration, so this is an indication, not a proof.
- **No duel run appears in W&B.** Never claim that dueling helped or failed.
- **What it led to.** The direction was dropped. Two weeks later the same idea reappears at decoding time.

---

### P1.5 June: epiplexity at decoding time

**New hypothesis.** Do not ask "which noise level teaches most?" but "which blanks, once filled, tell the model most about the rest?"

**Shared method.** At each step build several candidate sets U. For each U: fill it with the model's own predictions, run one extra forward pass, and score how much uncertainty fell on the blanks that remain. Commit the best U. No ground truth is used; "oracle" here only means "it pays for a lookahead".

| Commit | Score used to choose U | Candidate sets | Main change |
|---|---|---|---|
| `042698e` (1 Jun) | Entropy drop: sum over remaining blanks of `H_before - H_after` | greedy, high_entropy, spaced_0, spaced_1 | First version, plus a small "guide" network |
| `b6da3c4` (3 Jun) | Same | greedy, spaced_0, spaced_1 | Bug fix: candidates now stay inside the current block |
| `efee690` (5 Jun) | Decoding risk drop: `r_i = 1 - max p_i`, sum of `r_before - r_after` | Same | New proxy |
| `bac5e46` (9 Jun) | Both | spaced_0, spaced_1 only | Removes greedy; adds "always spaced, no lookahead" control |
| `ab4263e` (11 Jun) | Hybrid of 7 terms (below) | 6 families | "EpiPath" |

Details worth knowing:

- **Guide model (`042698e`).** A 2-layer transformer (4096 to 256, 8 heads) meant to predict good positions without lookahead. The training script uses a dummy random dataset and passes an argument that the model does not accept, so it was **never trained**. The commit title says "untested".
- **Bug in `042698e`.** Candidates were chosen from all blanks, not only the current block. Fixed two days later.
- **Honest docstring in `b6da3c4`:** "This uses Entropy Drop as the epiplexity proxy, which is not quite the proxy we want." That is why the risk proxy and the hybrid followed.
- **`bac5e46` is a good control.** It separates "spacing helps" from "choosing with lookahead helps". Its cache names (`_without_greedy`) suggest that with-greedy runs existed [I].
- **`ab4263e` hybrid score.** `0.5*dEntropy + 0.5*dRisk + 1.0*leverage + 1.0*EpiGain - 0.5*commit_risk - 0.1*cluster_penalty + 0.1*coverage`, each term z-scored within the pool. "Leverage" is the Jensen–Shannon distance between before and after, counted only where entropy fell. Residual uncertainty is `0.5*H + 1.0*max(0, 0.2 - margin)`. Seven hand-set weights and up to 7 passes per step.
- **Small scripts** compare paths on 1 to 5 prompts. No outputs were saved.

**Results.** The only measured number is a native baseline in `042698e` [V]: strict **22.21%**, flexible **36.85%**, n = 1319, LLaDA-8B-Instruct, 5-shot, 512 tokens, 64 steps, block 64.

> **Do not use 36.85% as the baseline for later results.** It commits 8 tokens per pass. The later runs commit 4 or fewer. From `b6da3c4` onwards you moved to 256 tokens, which fixed this.

**No lookahead accuracy from June is recorded.** After 11 June there is an 11-week gap, then a clean restart.

---

### P1.6 Late August: reproduce cleanly, then notice complementarity

#### P1.6.1 `6cd90e5` (29 Aug) "Reproduce the Ablation Study for Multiple Path Selections"

- Rebuilds two lookahead samplers from upstream (`entropy_drop.py`, `risk_reduction.py`) and evaluates full GSM8K (5-shot, 256/64/64).
- **Confound [C].** Entropy drop chooses from spaced_0, spaced_1, random and high_entropy. Risk reduction chooses only from spaced_0 and spaced_1. So "entropy against risk" also compares two candidate pools. Neither pool includes native greedy.
- Result files existed (greedy 28 Aug, entropy drop 29 Aug, named in `0ff2235:examples/path_selection/dependency_guided/p8_reduced_full_plan.json`), but **their accuracies are recorded nowhere I can read**.

#### P1.6.2 `dbb3be0` (30 Aug) "Ablation: add new insights" — the first ensemble idea

- `ablation_study.py` aligns the methods question by question and counts: only A correct, only B correct, both correct, **at least one correct**, and a **majority vote**.
- **Why this matters for the story.** This is the first time the question changes from "which rule is best?" to "do different rules solve different questions?" That is the ensemble hypothesis. Numbers not recorded.

#### P1.6.3 `70f114b` (31 Aug) "Ablasion: try humaneval"

- Extends the analysis to HumanEval (164 tasks). Voting is skipped because code answers cannot be compared as strings.
- Later documentation [D: `7f90766:examples/path_selection/experiments/01_selectors/README.md`] says the native HumanEval run scored **23.78%** (39/164) under a prompt protocol that did not match the upstream 47.0% setup, and that generation took 5,539 s for native against 28,843 s for entropy drop (about 5.2 times slower). **Entropy-drop accuracy on HumanEval is not recorded.**

---

### P1.7 Early September: attention-guided selection (`3161c5f`, `0ff2235`)

**Hypothesis.** Attention shows which blanks depend on which. If we commit the tokens that others depend on, and avoid committing two strongly linked blanks at the same time, decoding should make fewer mistakes.

#### P1.7.1 `3161c5f` (1 Sept): the measuring tool

- Captures query and key projections in the last 4 LLaDA layers with hooks, rebuilds attention outside the model, averages over heads and layers, and keeps only blank-to-blank entries [C: `dllm/core/samplers/dependency.py`].
- **Convention: `D[i,j]` = how much position i reads from position j.** Diagonal set to zero, rows renormalised to sum to 1.
- "Sink" columns (positions that everybody attends to, above the 0.99 quantile of incoming mass) are removed.
- An invariance check requires bit-identical logits with hooks off, on and removed, so that measuring does not change the model. The outcome of that check on the real model is not recorded.

#### P1.7.2 `0ff2235` (4 Sept): the full decoder (about 20,000 lines)

For each step [C: `parallel_candidates.py`, `adaptive_cardinality.py`, `candidates.py`]:

1. **Seed score.** `s[i] = sum_j D[i,j] * H[j]` ("outgoing"), plus support from already committed confident tokens (confidence at least 0.8).
2. **Seeds.** The best position first, then others in a random order (Gumbel noise, temperature 1).
3. **Conflict.** `K = 0.5 * (D + D^T)`, divided by its maximum.
4. **Companions.** Add positions one by one, maximising `s[p] - sum_{r in U} K[p,r] * (1 - min(c[p], c[r]))`. Linked pairs are penalised only when they are uncertain.
5. **Stop** at a fixed size, or when total entropy would exceed a budget (2.0 nats), or when marginal utility falls below tau.
6. **Verify.** N = 4 candidates, one lookahead pass each, choose the largest entropy drop *per token*.

**Problem in step 1 [I, from code].**
- "Outgoing" picks positions that *read from* uncertain blanks. Those are the most *dependent* positions, the opposite of the stated goal. The later "corrected seed" uses `D[j,i]`.
- Rows of D sum to 1, so `s[i]` is a weighted average of the entropies and is almost the same for every i. With Gumbel noise of temperature 1 added, most seeds are close to random.
- The score contains no confidence term. It can pick a blank the model is unsure about.

#### P1.7.3 Small pilots

**P2 (proxy study).** 256 frozen states from 32 GSM8K and 32 HumanEval examples [C]. It compares attention variants (incoming, outgoing, symmetric; with and without sink filter) with a one-position lookahead, using Spearman correlation, recall@4 and regret@4. The code comment calls outgoing + entropy weighting + no confidence "the G2 working default". Results not recorded. **P4** (batched lookahead benchmark) and **P5** (random, mixed, confidence and dependency proposals, N = 2/4/8, 8 examples per task) also left no recorded results.

**P6 (mechanism ablation) [W, 24 runs, 3 Sept].** First 8 documents per task, only **64 new tokens**, so answers are often cut off and absolute scores mean little. Correct out of 8:

| Companion rule | GSM8K k=2 | GSM8K k=4 | HumanEval k=2 | HumanEval k=4 | Sum /32 |
|---|---:|---:|---:|---:|---:|
| **top_confidence (no attention)** | 4 | 5 | 4 | 3 | **16** |
| correlated_together | 4 | 5 | 3 | 2 | 14 |
| soft_no_anchor | 5 | 3 | 2 | 2 | 12 |
| anchor_support_only | 5 | 4 | 2 | 1 | 12 |
| hard_low_conflict | 5 | 3 | 2 | 1 | 11 |
| **soft_full (chosen method)** | 5 | 3 | 2 | 1 | **11** |

W&B ids in table order (k=2/k=4 for GSM8K, then HumanEval): fer7p0zf/cpk5k6yu, svjm12jp/1udkjfgh; f8o8gc1p/7sf0ums7, ft6lzv39/1noiuxke; 6iot86tb/enjtba90, z227msw5/gvxlsxux; 65fjrcty/ii30iuvq, lcsvpnn5/5g6faxgi; jps2vn7a/5c9xvgx7, p3glvisn/r8p52ab8; ge6j4eit/p03j8nv6, o64w92e7/15n89i84. Two smoke runs with n = 1 are ignored (6lhpy8vb, 9slulp9r).

> **Honest reading.** n = 8 proves nothing. But already here the attention rule did not beat plain confidence, and k = 2 beat k = 4 overall (43/96 against 33/96). `soft_full` was carried forward on design grounds, not because it won.

**P7 (how many tokens per step?) [W, 3 Sept].** Again 64 new tokens.

*Calibration, documents 0–7, correct out of 8*

| Rule | GSM8K | HumanEval | Seconds per example (GSM8K) |
|---|---:|---:|---:|
| fixed k=2 | 5 | 2 | 11.6 |
| scheduler | 5 | 2 | 11.6 |
| joint size, per token | 5 | 4 | 39.8 |
| joint size, immediate cost | 4 | 3 | 42.4 |
| joint size, size penalty | 4 | 4 | 51.2 |
| entropy budget 0.5 / 1.0 / 2.0 | 4 / 4 / 4 | 4 / 4 / 4 | 12.9 / 10.7 / 9.6 |
| **marginal utility 0 / 0.25 / 0.5** | **3 / 3 / 3** | **1 / 1 / 1** | 7.3 / 7.2 / 9.1 |

*Comparison, documents 8–15*: fixed k=2 3 and 1; scheduler 3 and 1; joint 3 and 1; entropy budget 2 and 1; **marginal utility 0 and 1** (GSM8K and HumanEval, out of 8). Two runs failed first (59dc12y1, tj1hk85g) and were repeated.

*Confirmation, documents 16–79, n = 64*

| Rule | GSM8K | HumanEval | Both /128 | Seconds per example (GSM8K / HE) | Ids |
|---|---:|---:|---:|---:|---|
| fixed k=2 | 34 (53.1%) | 24 (37.5%) | 58 | 11.5 / 8.5 | 8z1iu5kk, qkn48b09 |
| fixed k=4 | 30 (46.9%) | 17 (26.6%) | 47 | 6.5 / 5.0 | rxwotfdm, 450t1ta0 |
| entropy budget 2.0 | 37 (57.8%) | 21 (32.8%) | 58 | 9.4 / 6.8 | vpsw6zzc, se4l5pl2 |

- **Decision:** entropy budget 2.0 was frozen. It ties fixed k=2 and is about 20% faster. The budget itself was chosen from a three-way tie on 8 examples.
- The warning about marginal utility (0 of 8) was visible here, five days before the full failure in P1.8.4.

**P8 plan.** A careful protocol was written first (`p8_evaluation_plan.json`): 7 methods, 4 benchmarks, 3 seeds, development documents excluded. It was then cut (`p8_reduced_full_plan.json`) to 2 methods, 1 seed, and full test sets that **include the development documents 0–79**. Smoke runs with n = 1 (9c8wao1r and others) only test the code.

#### P1.7.4 P8 full results on GSM8K [W]

| Method | Correct / 1319 | Flexible | Strict | Against native 909 |
|---|---:|---:|---:|---|
| Fixed 4 tokens, N=4, lookahead (lp3ndut2) | 671 | **50.87%** | 29.11% | **-18.0 pp**, z = -9.5 |
| Entropy budget 2, cap 4, N=4, lookahead (jdm2leax) | 939 | **71.19%** | 48.45% | +2.3 pp, p = 0.20 |

- **The fixed-4 result is the clearest negative finding of the phase.** Same tokens per pass as native decoding (4), about 308 passes instead of 64, and 18 pp worse. The proposals were bad, and lookahead could only choose among bad options.
- **The entropy budget repaired the damage** (+20.3 pp) by forbidding groups of uncertain tokens. It did not produce a significant gain over native decoding.
- **Both HumanEval runs generated all 82 of 82 examples on the logged worker, then crashed before scoring** (8e7d0whd, qunqf2k5). There is no HumanEval score. Generation took about 258 and 276 s per example. Two earlier attempts failed at once (pj7jdem0, au46tuwh).

**On "examples_total 660".** Each of the two workers logs its own half (1319 questions, padded to 660 each). The scores are over all 1319: accuracy × 1319 is an integer in every case, and the logged standard error equals `sqrt(p(1-p)/1318)` to five decimals. Verified for every full run in this file.

---

### P1.8 `f8e2ea7` (9 Sept): which parts matter? Ablations 1 to 6

All on full GSM8K, 5-shot, 256 tokens, block 64, seed 42, two GPUs. `steps=64` is passed but **not used** when the size rule is adaptive: decoding runs until every blank is filled [C: `entropy_drop.py`]. Base method = P8 entropy budget 2, N = 4.

| # | Run | Setting | Correct | Flexible | Strict | Against native 68.92% |
|---|---|---|---:|---:|---:|---|
| ref | jdm2leax | cap 4, budget 2, lookahead | 939 | 71.19% | 48.45% | +2.27, p=0.20 |
| 1 | f0a583ds | **no lookahead**, max confidence | 921 | 69.83% | 47.16% | +0.91, p=0.61 |
| 1 | 1rfcopv8 | no lookahead, min entropy | 919 | 69.67% | 46.32% | +0.76, p=0.67 |
| 1 | 12l0gzmo | no lookahead, **min** top-2 margin | 761 | **57.70%** | 36.77% | **-11.2** |
| 2 | 2ou5n0gb | cap 8, budget 1 | 939 | 71.19% | 48.22% | +2.27, p=0.20 |
| 2 | sdnitu8f | cap 8, budget 2 | 937 | 71.04% | 47.54% | +2.12, p=0.23 |
| 2 | 825iwg8s | cap 64, budget 1 | 921 | 69.83% | 47.38% | +0.91, p=0.61 |
| 2 | 7xwc43xw | cap 64, budget 2 | 939 | 71.19% | 48.22% | +2.27, p=0.20 |
| 2 | 0mtm6z2t | cap 64, budget 4 | 899 | 68.16% | 46.63% | -0.76, p=0.68 |
| 3 | zjuzho88 | cap 64, budget 2, **N=8** | 958 | **72.63%** | 51.10% | +3.71, p=0.036 |
| 4 | 0iklf1qo | marginal utility, tau 0 | 46 | **3.49%** | 0.91% | collapse |
| 4 | 6mr38clt | marginal utility, tau 0.25 | 46 | **3.49%** | 0.91% | collapse |
| 4 | 9qhg89h2 | marginal utility, tau 0.5 | 41 | **3.11%** | 0.99% | collapse |
| 5 | dtrt1rob | token temperature 0.5 | 886 | 67.17% | 45.79% | -1.74, p=0.34 |
| 5 | x66gp2z7 | token temperature 0.8 | 877 | 66.49% | 43.44% | -2.43, p=0.18 |
| 5 | za15ojfy | token temperature 1.0 | 821 | 62.24% | 41.93% | **-6.7**, p=0.0003 |
| 6 | t988wg37, xadyoo80, 8960m7xb | marginal utility with confidence, tau 1 or 2 | – | – | – | failed or crashed, no score |

**Never use the seconds per example to compare these runs.** The code was sped up between them (run tag `full_v1` 138 s per example, later `vectorized_soft_full_v1`), so time measures the software version, not the method [I].

#### P1.8.1 Ablation 1: is lookahead worth it?
- Removing lookahead loses 1.36 pp (939 against 921; p = 0.44). It saves about 70% of the passes: 404 down to 116 per question, measured on documents 0–99 (section P1.9.2).
- **`min_top2_margin` was designed backwards.** The code *minimises* the gap between the best and second-best token, so it picks the candidate the model is *least* sure about. That is why it lost 11 pp. Two weeks later the same statistic used the right way round (`max_top2_prob`) gave the best single 64-pass rule, 70.20%.

#### P1.8.2 Ablation 2: how many tokens at once?
- The cap barely matters (71.19, 71.04, 71.19 for cap 4, 8, 64 at budget 2). Budget 4 is worse (68.16%). Budget 2 is a reasonable setting.
- Motivation for removing the cap [D]: of 110,101 chosen actions, 66.31% hit the cap of 4, and most of those had almost no entropy (median 0.0037).
- **Earlier puzzle solved.** 71.19% appears in the docs for both cap 4 and cap 64. This is a coincidence, not an error: three different runs each scored exactly 939 (jdm2leax, 2ou5n0gb, 7xwc43xw), with different strict scores.

#### P1.8.3 Ablation 3: more candidates
- N=8 gives 72.63% against 71.19% for N=4 (+1.44 pp, p = 0.41) for roughly twice the lookahead cost.

#### P1.8.4 Ablation 4: why marginal utility collapsed to 3%
The rule keeps adding positions while `marginal[p] = s[p] - sum_r K[p,r] * (1 - min(c[p], c[r])) > tau` [C: `_construct_stopped_soft_full_subset`].

1. `s[p]` is a weighted average of the entropies of the other blanks. At the start of a block nothing is known, so entropy is high and `s[p]` is well above tau (0 to 0.5) for *every* position.
2. The penalty is small. K is divided by its single largest value, so most pairs are close to 0, and it is multiplied by a risk below 1.
3. **Nothing in the formula measures the cost of committing an uncertain token.** The method takes high uncertainty nearby as a reason to commit *more*.
4. With cap 64 nothing else stops it. More than half of the first block is committed in the first pass [D: audit of 8 Sept, in the ablation README]. Those tokens were predicted with no context, and committed tokens are never revised, so the answer is ruined.

Tau 0 and 0.25 giving the same score fits this: the threshold almost never acts. In P7 the cap of 4 had hidden the problem. **Lesson: a stopping rule needs a term for the risk of being wrong.** The entropy budget has one.

#### P1.8.5 Ablation 5: random sampling hurts
Accuracy falls steadily with token temperature: 71.19, 67.17, 66.49, 62.24% for 0, 0.5, 0.8, 1.0. Attempts to add diversity through randomness cost accuracy in a single sample. One extra run is incomplete (g76uwbwv, 1,099 of 1,319, no score); six early runs failed or crashed without output.

---

### P1.9 Mid September: diagnose, then correct

#### P1.9.1 `793459d` (11 Sept): ablation 7, fixed size and corrected seeds

Documents 0–299, always 4 tokens, lookahead on. Expected passes per question: 308 for N=4 and 548 for N=8 [D].

| Arm | Seed score |
|---|---|
| D | `sum_j D[i,j] H[j]` (old, outgoing) |
| C | confidence only, for seeds and companions |
| CD | `c[i] * sum_j D[i,j] H[j]` |
| **I** | `c[i] * sum_j D[j,i] H[j]` (corrected: how much uncertain blanks read *me*) |
| **IE** | `c[i] * exp(-H[i]) * sum_j D[j,i] H[j]` (also prefers certain positions) |
| CS | `c[i]` for the seed only |

- **Recorded results [D]:** I = 213/300 (71.0%), IE = 214/300 (71.3%). The README itself says one question "did not establish a reliable advantage".
- **Not recorded: D, C, CD and CS.** CS and C are the arms that would show whether *attention* or only *confidence* helps. They matter most and should be looked up.
- **A comparison you did not make [I].** Native decoding on the same 300 documents scores **220/300 (73.3%)** with 64 passes [W 6qjkpab7]. So the corrected attention seeds at fixed size 4 were still not better than native decoding, with about 5 times the passes or more. (Difference not significant: p = 0.58.)

#### P1.9.2 `f911c48` and `7f90766` (15 Sept): the "training-free" diagnostic suite

**Question.** Is decoding limited by bad proposals, bad selection, or committing linked tokens together? GSM8K documents 0–99, 300 frozen states (3 per problem). Results below are pooled over the two workers [W, 12–13 Sept].

**Full decoding on documents 0–99**

| Stage | Arm | Correct /100 | Passes per question | Tokens per pass |
|---|---|---:|---:|---:|
| ref | Old attention + entropy lookahead | 68 | **403.9** | 3.1 |
| ref | Old attention, no lookahead | 67 | 116.2 | 2.2 |
| 04 | Keep raw attention mass | 68 | 123.8 | 2.1 |
| 07 | Affordable companions | 67 | **75.2** | 3.4 |
| 06 | **Confidence ≥ 0.80, no attention** | 75 | 91.6 | 2.8 |
| 06 | **Confidence ≥ 0.90, no attention** | **79** | 104.9 | 2.4 |
| 06 | **Confidence ≥ 0.95, no attention** | **79** | 117.0 | 2.2 |
| 06 | Confidence ≥ 0.80, attention ranking | 75 | 88.3 | 2.9 |
| 06 | Confidence ≥ 0.90, attention ranking | 78 | 102.6 | 2.5 |
| 06 | Confidence ≥ 0.95, attention ranking | 78 | 114.8 | 2.2 |
| 05 | Confidence ≥ 0.80, block 256 | 50 | 96.4 | 2.7 |
| 05 | Confidence ≥ 0.90, block 256 | 47 | 118.3 | 2.2 |
| 05 | Confidence ≥ 0.95, block 256 | 49 | 134.2 | 1.9 |

The confidence rule: commit up to 4 positions whose confidence passes the threshold; if none does, commit the single most confident one [C: `build_confidence_threshold_candidates`].

> **This is the most informative table of the phase.**
> - **Plain confidence beat the old attention rule at equal cost**: 79 against 67 of 100, with 117 against 116 passes on the same questions (unpaired p = 0.056; n is small).
> - **Attention ranking added nothing on top of confidence**: 75/75, 79/78, 79/78.
> - **Blocks matter a lot**: removing the left-to-right block structure costs 25 to 32 questions out of 100.
> - The full runs f0a583ds and jdm2leax give the same answers as the two reference arms on all 100 overlapping questions [D: 01_selectors README]. So the passes measured here (116 and 404) apply to those full runs, at least on these 100 questions.
> - These 100 questions are development data. The winning confidence rule was never run on the full set.

**Same-state diagnostics [W]**

- **Lookahead against cheap selection on identical states** (ids 26ac354c…, 7fff0411…). They pick exactly the same action in 97 of 300 states (adaptive) and 81 of 300 (fixed 4). When only one of the two leads to a correct answer, lookahead wins 8 to 2 (adaptive) and 10 to 3 (fixed 4); exact p = 0.11 and 0.09. In all other states the final answer is equally right or wrong. **Lookahead has a small real tendency to help, too small for its price.**
- **Does the seed change its companions?** (ccbed8a9…, ba46118f…). In fixed groups of four, committing the seed first changes 16.2% of the companion tokens (583 of 3,600). In entropy-budget groups it almost never does (1 of 2,379). The budget already keeps only stable tokens.
- **Does refreshing the companions help?** 25 improvements and 25 regressions in 519 interventions, for fixed 4. In adaptive groups, 0 changes in 503. This matches the README exactly.
- **Conflict does predict instability** [D: `7f90766:examples/path_selection/experiments/02_precedence/README.md`]: tokens flip in 33.3% of the lowest-conflict quarter and 60.3% of the highest. The signal is real, but acting on it did not change accuracy.
- Stage 03 (proposal pools) ran (07b49008…, cbf7f3ba…), but its accuracy results are not in the W&B totals.

**`7f90766` "No testing during GPU job".** Two benchmark jobs (240498, 240499) failed before loading the model because of an import error in the tests, so tests were moved to a separate CPU job. The planned "lookahead only for the first action" hybrid has no recorded result.

**`diversity_vote.py` (in `f911c48`).** A CPU script for a plurality vote over the saved answers of seven methods on 1,319 questions, with an "any method correct" ceiling. This is the second appearance of the ensemble idea. **Its output is not recorded.** It is worth finding: it answers directly whether these decoding rules are complementary.

---

### P1.10 `5416306` (17 Sept) "Dependency aware max confidence working": is 78.5% real?

This is the highest score of the phase and the one a committee will examine most closely.

#### P1.10.1 What was run

| Run | Seed | Selector | N | Cap | Correct | Flexible | Strict |
|---|---|---|---:|---:|---:|---:|---:|
| f0a583ds (4 Sept) | old, outgoing | max confidence, no lookahead | 4 | **4** | 921 | 69.83% | 47.16% |
| 7xwc43xw (5 Sept) | old, outgoing | entropy lookahead | 4 | 64 | 939 | 71.19% | 48.22% |
| lek72x32 (16 Sept) | **corrected IE** | entropy lookahead | 4 | 64 | 957 | 72.55% | 49.51% |
| **ye5zuxbf** (15 Sept) | **corrected IE** | **max confidence, no lookahead** | 4 | 64 | **1036** | **78.54%** | 53.90% |
| **vm8y6lwe** (16 Sept) | **corrected IE** | **max confidence, no lookahead** | 8 | 64 | **1034** | **78.39%** | 54.44% |

All five: same model revision, 5-shot, 256 tokens, block 64, entropy budget 2, seed 42, temperature 0 [C, from the W&B configs].

#### P1.10.2 What exactly differs

- **f0a583ds → ye5zuxbf: two changes at once.** (a) Seed score, from "reads uncertain blanks" to "is read by uncertain blanks, is confident, and has low entropy". (b) Cap from 4 to 64. The gain is +8.7 pp (z = 5.1). The seed is probably responsible, because raising the cap alone changed nothing in the lookahead runs (71.19 to 71.19) [I]. This was not tested for the no-lookahead selector.
- **lek72x32 → ye5zuxbf: only the selector changes** (and the batching of lookahead). Cheap confidence beats expensive lookahead by 6.0 pp (z = 3.6).
- **7xwc43xw → lek72x32: only the seed changes** (and batching). +1.4 pp, p = 0.44. So the corrected seed does little *with* lookahead.
- **N = 4 against 8:** no difference (1036 against 1034).

#### P1.10.3 Is it a real gain, or more compute?

**It is a real score, on the full test set, far above 64-pass native decoding** (+9.6 pp, z = 5.6, p = 2e-8, which survives a correction for 20 tries). **But it is not compute-matched.**

- `steps=64` in the config is **not** used by this method. It decodes until the block is full.
- **The number of passes was not logged** (`diagnostic_retention=none`).
- **Estimate [I]:** the diagnostic re-run 9xqrro97 has the same algorithm settings but crashed at 491 of 660. It averaged 22.4 s per question. Its last question took 13.3 s and 85 passes. Scaling gives about **144 passes, i.e. 1.8 tokens per pass**. This rests on one question's timing, so treat it as "roughly 110 to 180".
- The same estimate for the lookahead run lek72x32 is about 44 decoding steps, or 5.8 tokens per step (about 220 evaluated states).

**Why max confidence wins [I].** It compares candidates by *average* confidence. Adding companions usually lowers the average, so it prefers small, safe groups. Of the 85 commits in that last question, 77 were single tokens. The lookahead score prefers larger groups. So the selector quietly changes the number of tokens per pass, which is the strongest known factor (section P1.2.1).

#### P1.10.4 Does attention deserve the credit? Current evidence says probably not

1. **Native LLaDA reaches 78.24% (1032/1319) with one token per pass** and no attention (c7jdn52s, 10 Dec). That run is 0-shot with block 16, so it is not a matched control, but the two scores are the same within noise (difference 0.3 pp, p = 0.85).
2. **Confidence alone, without attention, gave 79/100 at about 105 passes** on documents 0–99, and adding attention ranking gave 78/100 (section P1.9.2).
3. The corrected seed contains the factors `c[i] * exp(-H[i])`. It is largely a confidence rule.
4. The arm that would separate the two (CS, confidence seed only) has no recorded result.

#### P1.10.5 What can be said in the defense

> **Safe claim.** "Choosing small, confident groups raised LLaDA from 68.9% to 78.5% on GSM8K, without lookahead. The gain comes with more forward passes than the 64-pass baseline. It reaches the accuracy that native LLaDA shows at one token per pass, with fewer passes than 256 (my estimate is 30 to 55% fewer; the real count was not logged)."
>
> **Do not claim.** "Attention-guided selection improves LLaDA by 10 points."

If the matched control confirms it, this is a **speed** result (same accuracy, fewer passes), not an accuracy result.

#### P1.10.6 The missing control, and what it costs

| Run (full GSM8K, 5-shot, 256 tokens, block 64) | What it decides | Estimated GPU time [I] |
|---|---|---:|
| Native greedy, 128 steps | Equal-pass comparison for 78.5% and for the unanimous vote | about 3.3 GPU-hours |
| Native greedy, 256 steps | Ceiling without any method | about 6.5 GPU-hours |
| Confidence ≥ 0.90, no attention | Does plain confidence match 78.5% on the full set? | about 3.2 GPU-hours |
| ye5zuxbf settings with seed `confidence` (CS), diagnostics on | Does attention add anything? Also logs true passes | about 8 GPU-hours |

Basis: 0.069 s per pass and 8.7 s per question in the W&B benchmark runs (on that hardware), and 22.4 s per question for ye5zuxbf. Model loading is not included. **You have to submit these; I ran nothing.**

#### P1.10.7 Runs that did not finish

- **Corrected seed with N=8 and lookahead never completed**: ciplx1jo stopped at 655 of 660 with no score; ievm03yg and agwll8q7 were partial resumes.
- Out-of-memory failures (jobs 245636, 245637 [D]) came from building full-size 32-bit entropy tables. They were fixed by computing entropy 64 rows at a time.
- Failed or crashed without a score: 476a75df, 3viaqeuf, xv2hh3al, uu47yl5g, rstwf28v, fbm3p9fv, neo95vo7, 9xqrro97, x7g32znd.

---

### P1.11 18 to 24 September: from one rule to a vote

#### P1.11.1 `de17d9b` (20 Sept) "Simple token selection ensemble"

**Why.** Months of designing one best rule gave small gains. The counts from `dbb3be0` asked whether different rules solve different questions. The new idea is simple: let several rules vote (motivation is inference; the commit has no explanation).

**Method [C: `dllm/core/samplers/ensemble.py`].** One LLaDA model, one forward pass per step. Three rules rank the same blanks:

| Rule | Score |
|---|---|
| low_confidence (native) | probability of the predicted token |
| min_entropy | `-H` of the full distribution |
| max_top2_prob | `p1 - p2` |

Each rule proposes its best `ceil(0.10 * remaining blanks in the block)` positions. Then:
- **`candidate_expansion`**: commit positions that **all three** rules proposed. If there are none, let every rule propose more until one position is agreed.
- **`majority_voting`**: commit positions proposed by **at least two** rules.

There is no fixed number of steps. **The vote decides only *where* to write, never *which token*.** All rules use the same model's prediction.

#### P1.11.2 Results on full GSM8K [W, 18–19 Sept, n = 1319]

| Method | Correct | Flexible | Strict | Tokens per pass | Passes per question | Against native |
|---|---:|---:|---:|---:|---:|---|
| Native confidence (5tiyijmh) | 909 | 68.92% | 47.16% | 4.00 | 64.0 | – |
| min_entropy alone (0qii42fr) | 831 | 63.00% | 41.32% | 4.00 | 64.0 | **-5.9, p=0.001** |
| max_top2_prob alone (5axgmxli) | 926 | 70.20% | 47.84% | 4.00 | 64.0 | +1.3, p=0.47 |
| **Majority vote (233hlaif)** | 870 | **65.96%** | 44.96% | 2.62 | **97.6** | **-3.0, p=0.11** |
| **Unanimous vote (eva8230l)** | 959 | **72.71%** | 50.95% | 2.00 | **128.0** | +3.8, p=0.032 |

Passes are computed from logged steps: 128,752 / 1319 and 168,799 / 1319. Voting itself adds no passes; the extra cost comes from committing fewer tokens each time.

**First 300 documents, earlier variants [W, 18 Sept]**

| Run | Setting | Correct /300 | Passes per question |
|---|---|---:|---:|
| 6qjkpab7 | native | 220 (73.3%) | 64 |
| muky5n9t | max_top2_prob | 214 (71.3%) | 64 |
| x22hoswz | min_entropy | 201 (67.0%) | 64 |
| koe4769u | majority, 10%, early growth version | 86 (**28.7%**) | 24.0 |
| jw3eqobi | unanimous, 10%, early growth version | 117 (39.0%) | 35.6 |
| iw0bdwpo | unanimous, 25% | 155 (**51.7%**) | 73.4 |
| 24qgjcdh | majority, 10% | 207 (69.0%) | 97.5 |
| 9ecgdakx | unanimous, 10% | 220 (73.3%) | 129.0 |

("Early growth version" uses a `candidate_growth=0.25` option that is not in the committed code.) Small tests with n = 1 or 5 (5pm7cpsm, gfiq9pr8, kavq96i6, uas1vava, pwnx5m7y, l0lvhw4d) and two crashes (r23iikha, 2mmxpce9) carry no evidence.

#### P1.11.3 What this teaches

1. **The unanimous vote helps, but it pays with twice the passes.** 128 against 64. Without native decoding at 128 passes, we cannot say that *voting* helped.
2. **The majority vote is worse than native, even with 50% more passes.** Two likely reasons [I]:
   - **It commits too much too early.** "10% of what remains" means up to 7 tokens at the start of a block, when context is weakest, and 1 at the end. Native uses 4 throughout.
   - **min_entropy is a weak voter** (63.0% alone), and it is one of the two votes in two of the three possible pairs.
3. **When tokens are committed matters as well as how many.** The 25% variant uses *more* passes than native (73 against 64) but drops from 73.3% to 51.7%.
4. **The three rules barely disagree.** In the full majority run each rule proposed 2.67 positions on average. All three agreed on 1.72 of them (64%). Native and top-2 agreed on 2.23 (83%). All three scores come from the same probability vector, so their errors are shared. **An ensemble needs independent errors, and one model cannot supply them.**

#### P1.11.4 `10a8fdd` (24 Sept) "Hard ensemble with all proposed tokens"

- Adds the policy `all`: commit the **union** of the three rules' proposals, each proposing the scheduled number k. This becomes the new default.
- It commits at least k tokens per step, so it uses *fewer* passes than native decoding. By section P1.2.1, lower accuracy would be expected for that reason alone [I].
- Naming trap: `slurm.sh all` still means "run both agreement policies", not the new policy.
- **No result recorded in the repo or in W&B.**

---

### P1.12 What worked

| Finding | Strength |
|---|---|
| Small, confident commits: 78.5% (corrected seed + max confidence) and 79/100 (confidence threshold) | Large and measured, **not compute-matched** |
| Entropy budget as a safety limit: 50.9% → 71.2% against fixed 4 | Strong (z = 10.7), but it mostly repairs a weak proposal rule |
| Unanimous vote: +3.8 pp | Moderate, at twice the passes |
| `max_top2_prob` alone: +1.3 pp at equal cost | Not significant. A free, fair comparison |
| Removing lookahead: 70% fewer passes for -1.4 pp | Useful simplification |
| Attention conflict predicts which tokens are unstable (33% against 60%) | Real signal [D], no accuracy benefit found |
| Engineering: exact-logit checks, frozen protocols, per-question alignment, honest negative notes in READMEs | Good practice worth mentioning |

### P1.13 What did not work

| Attempt | Outcome | Reason |
|---|---|---|
| Epiplexity duel in fine-tuning | No result; plain fine-tuning itself showed no validation gain | Signal dominated by sampling noise [I] |
| Guide network | Never trained | Placeholder data |
| Entropy lookahead | +1.4 pp over cheap selection, not significant, 3.5 times the passes | Falling entropy is not the same as being right |
| Attention seeds, fixed 4 | **-18 pp** | Wrong direction and no confidence term [I] |
| Marginal-utility stopping | **3%** | No cost for committing uncertain tokens |
| Minimising the top-2 margin | -11 pp | Sign the wrong way round |
| Refreshing linked companions | 25 better, 25 worse | Instability is not the same as error |
| Decoding without blocks | 47 to 50 of 100 against 75 to 79 | Loses the left-to-right order |
| Random token sampling | Up to -9 pp | Noise without a way to choose |
| Majority vote of three rules | -3 pp | Correlated voters, early over-commitment |
| HumanEval for these methods | Runs crashed before scoring | No code result in this phase |

---

### P1.14 Discrepancies, uncertainties and missing data

**Resolved**
- "71.19%" for both cap 4 and cap 64 is a real tie (three runs with 939 correct).
- "660 examples" is one of two workers. All full scores are over 1319.
- The native baseline at 256/64/64 is 68.92% (909/1319), run in the ensemble code tree on 19 Sept. An earlier native run (28 Aug) exists, but its score is not recorded. The two code trees set suppression options differently in their configs, so a small mismatch is possible.

**Open**
1. **Real pass count of the 78.5% runs.** Only my estimate exists.
2. **Matched native baselines** at 128 and 256 passes, 5-shot, block 64.
3. **Ablation 7 arms C, CS, D, CD.** Ablation 7 has no W&B runs. Look for `/home/sarthak.malla/dllm-selection-ensemble/research_ideas/approaches/corrected_seed_results_2026-09-11.md`.
4. **Seven-method vote and its "any correct" ceiling.** Expected at `/home/sarthak.malla/dllm-selection-ensemble/eval_results/path_selection/ablation/diversity_vote_table_v1/report.md`.
5. **August results** (greedy, entropy drop, risk reduction, and their overlap counts).
6. **All June lookahead results** and every duel result.
7. Which arm (N=4 or 8) the "I 213, IE 214" numbers belong to.
8. All p-values here are unpaired. Paired tests need the per-question files.

**Items 3 to 6 are probably still on disk in the original account's folder.** You should be able to open them directly. That is the most valuable half hour of preparation for this phase.

**Limits of scope.** One model (LLaDA-8B-Instruct), essentially one benchmark (GSM8K), one seed. No valid HumanEval, MBPP or MATH score exists for any Phase 1 method; the P6–P7 HumanEval pilots used 8 to 64 examples and 64 tokens.

---

### P1.15 Index of remaining W&B runs

| Runs | What | State |
|---|---|---|
| 91ebd4f0…, 8d2fdb91… | P1.9.2: old attention + entropy lookahead | finished |
| eeb5ba75…, 0b92f446… | P1.9.2: old attention, no lookahead | finished |
| a91c2cab…, 405c3172… | P1.9.2: keep raw attention mass | finished |
| b2ab2658…, 1789ec50… | P1.9.2: affordable companions | finished |
| ce3d49b8…, 24ebde64… / 98f97a8b…, ab397758… / f715fe87…, 262de879… | P1.9.2: confidence ≥ 0.80 / 0.90 / 0.95, block 64 | finished |
| 69ce9ec2…, 8093eb4d… / f447d92f…, 80070495… / 29bb8767…, ef3aae91… | P1.9.2: confidence ≥ 0.80 / 0.90 / 0.95, block 256 | finished |
| 65c2699d…, 536e502f… / e47e8cd1…, 3a942146… / 794d5967…, f1bf3940… | P1.9.2: attention ranking after confidence ≥ 0.80 / 0.90 / 0.95 | finished |
| 3cl3gduw, 64crg06m, 761ocwj7, 4b2q6ic5, 0cdc56zj, gsiqvotu | Ablation 5, first tries | failed or crashed, replaced |
| elsgty33, h307a9im, j068etga | P7 smoke, n=1 | finished, no evidence |
| 74m8v5ec, ey6pw7fs, vrfv3fyw, fimkm70l, rakpgvpx, pvx93glt, uqxuy0oz, 0ligmgmt, vg94ds15, exficajn, exgosqxw, gyakk85r, 36u7ad1k, 456wi0ca, lvgj1xqm, kp5ma9bw, 60yezvgg, kybt8j0s, pa9zlcl8, k1111um0, 8k3lqy48, tkf9vsa8 | P7 calibration, n=8 | table in P1.7.3 |
| 5p9ba54n, fw5i19xr, ayjh4r19, fjo3ylvu, 3i5b6kcy, id5mwvlw, ybk8tgv5, yt7z3p0n, ia766ain, lule5vlq | P7 comparison, n=8 | text in P1.7.3 |
| 9c8wao1r, 1qbyilzw, klgnjxi9, 6arcq095, yif4kc0s, 4hohvant, ydahobc2, 3onjfkwr, 362hk618 | P8 smoke, n=1, 512 tokens (MBPP 256) | finished, no evidence |
| vrbnzioc, v6juj6x3 | P8 smoke, N=8 confidence | crashed |
| pda36th1 | P8 fixed 4, first try, 85 of 660 | crashed, replaced by lp3ndut2 |
| y0qgyn7f, 9ld76cbi, 33h09qqo | Ablations 2 and 4, first tries | crashed or failed, replaced |
| 087b2064…, 8ff9df52… | Collecting the 300 states (same trajectory as the 68/100 reference) | finished |
| 2729e730…, 4afd8cfa… | Attention-mass diagnostics on the same states | finished |
| 8e7y4yo2 onward in `runs_dllm-ensemble.jsonl` | Later phases | not covered here |

---

## Phase 2. TSE is born, and two tokenizers fight back (25 September to 24 November)

**Where.** `/home/juan.guevara/naruto/dllm-epiplexity`, now on branches `tse-dllm`, `ctca-correction-plan` and `dllm-ensemble`. Raw files exist from 28 October. Earlier numbers are W&B totals.

### P2.1 The phase in one page

1. **Same model fused with itself at two temperatures (LLaDA T=0.2 + T=0.7), full GSM8K:** 69.75% and 69.22% against 67.25-68.16% for the single-model controls [W]. The direction is positive but **not statistically significant** (best case p=0.17 unpaired). It is also confounded, and a single LLaDA with a different ranking rule had already reached 70.20%.
2. **Two different models with different tokenizers (LLaDA + Dream, "CTCA"):** early runs collapsed (5.31%, 1.21%). After a Dream logit-shift bug was fixed, the next run gave 38.29%. That is still 17 points below LLaDA alone at the same budget (55.42%).
3. **Vocabulary projection was the next real fault.** Dream's space token was mapped to LLaDA's " and". Fixing exact-shared tokens and using ptb=1.0 raised LLaDA-master from 26/300 to 187/300.
4. **After the fixes, no GSM8K-300 ensemble beat LLaDA alone.** Best ensemble 197/300; LLaDA endpoint 209/300; native LLaDA 212/300.
5. **Complementarity is real, but the methods did not capture it.** An oracle that picks the right model per question gets 255/300. Fusion instead *breaks* 24 to 40 of the 138 questions that both models already solve alone (my measurement).
6. **The cleanest experiment of the phase is a negative one.** A frozen rule that looked good at n=32 (28 vs 26 vs 24) was replicated on 768 new questions: fused 551, LLaDA 575, Dream 560, Dream sampled twice 556.
7. **The Nov 24 runs open Phase 3.** Dream-master gives 206/300 against LLaDA 201/300, which is not significant (p about 0.66).

---

### P2.2 Chronological results table (all W&B runs plus on-disk runs)

Times are UTC as recorded by W&B. Counts are rate x n. "Supp" = begin-suppression: a position whose top token is EOS or turn-end gets commit score minus infinity, so EOS can only be committed last [C 340d9e7].

#### P2.2.1 Same-tokenizer TSE, full GSM8K (n=1,319, 5-shot, 512/128/32)

| Date | Job | Commit state | Setting | Flex | Strict | Source |
|---|---|---|---|---:|---:|---|
| Sep 26 13:38 | 278998 | `0009332`/`375e850` | LLaDA-8B-Instruct, T=1, supp on | 891 = **67.55** ±1.29 | 43.29 | W&B i94u5dvs |
| Sep 26 15:36 | 279124 | `375e850` | LLaDA, probability T=0.2, supp on | 899 = **68.16** ±1.28 | 47.46 | ubw7isrp |
| Sep 26 18:29 | 279125 | `375e850` | LLaDA, probability T=0.7, supp on | 887 = **67.25** ±1.29 | 45.72 | ppvzluic |
| Sep 26 22:20 | 279126 | `375e850` | **LLaDA x LLaDA**, T=0.2 + 0.7, alpha=0.5, rank = confidence x JS agreement, **no supp** | 920 = **69.75** ±1.27 | 45.57 | 886d8chk |
| Sep 28 14:55 | 283167 | `48d2d8b` | **LLaDA-MoE Instruct + Instruct-TD**, T=1/1, alpha=0.5 | 518 = **39.27** ±1.35 | 25.47 | 3vefvvqu |
| Oct 13 19:14 | 310669 | `659cc74`/`4b06213` | LLaDA x LLaDA as above, rank = **fused confidence only**, no supp | 913 = **69.22** ±1.27 | 46.55 | sd5w62ry |

Context from the previous phase (Sep 19, `runs_dllm-ensemble.jsonl`), same model, n=1,319, 5-shot, but 256/64/**64** and **no suppression**:
greedy 909 = 68.92; min-entropy ranking 831 = 63.00; `max_top2_prob` ranking 926 = **70.20**.

#### P2.2.2 Cross-tokenizer CTCA and matched native runs, full GSM8K (n=1,319, 5-shot)

| Date | Job | Setting | Flex | Strict |
|---|---|---|---:|---:|
| Oct 1 | 290185 | CTCA, 384/32/32, bs16 | crashed at 64/1,319 | - |
| Oct 3 11:36 | 290383 | CTCA, 384/**32**/32, sparse top-64 Procrustes map | 70 = **5.31** ±0.62 | 3.34 |
| Oct 7 04:17 | 297137 | CTCA, 384/64/32, **relative-anchor** map, all shared anchors | 16 = **1.21** ±0.30 | 0.00 |
| Oct 13 12:18 | 310657 | Native Dream, 384/64, entropy alg, top-k 50, bs16 | 535 = **40.56** ±1.35 | 18.73 |
| Oct 13 20:45 | 310652 | CTCA Dream-master, **same recorded settings as 297137**, after the Dream shift fix | 505 = **38.29** ±1.34 | 36.62 |
| Oct 14 13:09 | 312127 | Native LLaDA, 384/64/32, supp on | 731 = **55.42** ±1.37 | 32.45 |

`EXPERIMENTS.md` still lists native LLaDA as "running", with failed jobs 310867 and 312048. W&B shows the third attempt, 312127, finished.

#### P2.2.3 GSM8K first 300 questions (512/128 unless noted, bs8)

| Date | Job | Setting | Flex | Strict |
|---|---|---|---:|---:|
| Oct 15 14:49 | 314638 | Native Dream, 5-shot, maskgit_plus, greedy, **supp on** | 28 = **9.33** | 9.00 |
| Oct 16 00:07 | 314694 | Native LLaDA, 5-shot, confidence rank, supp on | 212 = **70.67** | 46.33 |
| Oct 16 23:17 | 317542 | CTCA **Dream-master**, 5/5-shot, T 1/1, old map, supp on (note C) | 153 = **51.00** | 49.67 |
| Oct 18 22:37 | 323687 | Native Dream, 0-shot, sampling T=0.1, ptb 0.1, supp on | 22 = **7.33** | 0.33 |
| Oct 19 08:09 | 323689 | CTCA **LLaDA-master**, 5/5-shot, T 1/1, old map, supp on (note C) | 119 = **39.67** | 13.33 |
| Oct 19 14:14 | 323689 | Same but declared LLaDA 5-shot / Dream 0-shot (note C) | 119 = **39.67** | 13.33 |
| Oct 20 07:19 | 323690 | As above with **ptb=0.1** (note C) | 21 = **7.00** | 0.00 |
| Oct 21 01:43 | 327581 | Native LLaDA, **entropy ranking**, supp on | 165 = **55.00** | 33.67 |
| Oct 21 02:18 | 327581 | Native Dream, 0-shot, T=0.1, **entropy ranking**, supp on | 30 = **10.00** | 0.00 |
| Oct 21 08:20 | 327582 | CTCA LLaDA-master, ptb=0.1, **entropy ranking** (note C) | 10 = **3.33** | 0.00 |
| Oct 26 08:18 | 248059 | Native Dream, n=**32**, bs**1**, supp on | 15/32 = 46.88 | 9.38 |
| Oct 26 08:25 | 248066 | Native Dream, n=**32**, bs8, **supp off** | 20/32 = 62.50 | 0.00 |
| Oct 26 09:44 | 248130 | Native Dream, 0-shot, T=0.1, bs8, **supp off** | 170 = **56.67** | 0.00 |
| Oct 29 04:50 | 350510 | CTCA LLaDA-master, ptb=0.1, old map, Dream supp off | 26 = **8.67** | 0.00 |
| Oct 29 05:07 | 350508 | **alpha=1 endpoint** (LLaDA only, through CTCA) | 209 = **69.67** | 44.33 |
| Oct 29 06:13 | 350512 | CTCA Dream-master, ptb=0.1, old map, supp off | 139 = **46.33** | 9.67 |
| Oct 29 16:12 | 352165 | **alpha=0 endpoint** (Dream only, through CTCA), ptb 1 | 184 = **61.33** | 0.67 |
| Oct 29 17:07 | 352347 | CTCA Dream-master, **exact-shared map**, ptb=1 | 194 = **64.67** | 48.33 |
| Oct 29 17:26 | 352346 | CTCA LLaDA-master, **exact-shared map**, ptb=1 | 187 = **62.33** | 47.00 |
| Nov 4 | 368728 | Dream-master, tuned map (anchor T .03, projection T .10) | 197 = **65.67** | 49.33 |
| Nov 4 | 368727 | LLaDA-master, tuned map | 183 = **61.00** | 46.67 |
| Nov 17 | 415140 | Dream-master, tuned map, **JS-weighted ranking** | 174 = **58.00** | 45.00 |
| Nov 17 | 415139 | LLaDA-master, tuned map, **JS-weighted ranking** | 171 = **57.00** | 45.33 |

Note C: these runs may have given the auxiliary model the wrong prompt. See section P2.3(f).

#### P2.2.4 Greedy GSM8K-300, new code `78f16d4` (Nov 24; opens Phase 3)

256/64/**16**, 5-shot for both models, bs16, no suppression, ptb 1. [V: four JSON files `ctca_gsm8k_cot_llada_dream_gsm8k300_greedy_*_43348{1..4}_*.json`, and W&B]

| Job | Setting | Flex | Strict |
|---|---|---:|---:|
| 433481 | LLaDA only | 201 = **67.00** ±2.72 | 44.33 |
| 433482 | Dream only | 193 = **64.33** ±2.77 | 60.00 |
| 433483 | CTCA Dream-master | 206 = **68.67** ±2.68 | 62.67 |
| 433484 | CTCA LLaDA-master | 190 = **63.33** ±2.79 | 57.33 |

Dream-master vs LLaDA: +1.67 pp, CI [-5.8, +9.1], p=0.66. Dream-master vs Dream: +4.33 pp, p=0.26. LLaDA-master vs LLaDA: -3.67 pp, p=0.35 (all unpaired z; no per-question samples were saved). Earlier attempts 433461/433462/433471/433472 died on `ModuleNotFoundError: trl` [V .err].
Phase 3's full-set numbers in `b986c2a:ctca_report.tex` are LLaDA 67.70, Dream 62.70, Dream-master 66.11, LLaDA-master 63.15, so the +1.67 does not survive n=1,319.

#### P2.2.5 HumanEval (n=164, pass@1, 768/192)

| Date | Job | Setting | pass@1 |
|---|---|---|---:|
| Oct 15 | 314532 | Dream smoke, 1 problem | 1/1 (not a result) |
| Oct 15 15:55 | 314638 | **Native Dream**, whole-canvas, bs8 | 54 = **32.93** ±3.68 |
| Oct 16 00:07 | 314694 | Native LLaDA, bs8 | stopped at 128/164 (running 22.66) |
| Oct 16 19:05 | 317552 | **Native LLaDA**, bs4 | 32 = **19.51** ±3.10 |
| Oct 19 08:44 | 323688 | CTCA Dream-master, old map (note C) | 27 = **16.46** ±2.91 |
| Nov 5 | 369394 | CTCA LLaDA-master, exact-shared | 21 = **12.80** ±2.62 |
| Nov 5 | 369395 | CTCA Dream-master, exact-shared | 29 = **17.68** ±2.99 |
| Nov 6 | 369396 | alpha=1 endpoint (LLaDA through CTCA) | 32 = **19.51** ±3.10 |
| Nov 6 | 369397 | alpha=0 endpoint (Dream through CTCA) | 32 = **19.51** ±3.10 |

`EXPERIMENTS.md` lists the first group as planned or failed; W&B has their scores.

#### P2.2.6 Small mechanism pilots (GSM8K, zero-shot, 256/128/16, bs1)

See section P2.6. All numbers there are [V] from the report JSONs unless tagged.

---

### P2.3 Six questions that needed a closer look

#### (a) Same-checkpoint temperature fusion: is 69.75 / 69.22 a real gain?

| Comparison (n=1,319) | Diff | 95% CI (unpaired) | p |
|---|---:|---:|---:|
| fused 279126 vs T=1 | +2.20 pp (+29 questions) | [-1.3, +5.7] | 0.22 |
| fused 279126 vs T=0.2 (best control) | +1.59 pp (+21) | [-1.9, +5.1] | 0.38 |
| fused 279126 vs T=0.7 | +2.50 pp (+33) | [-1.0, +6.1] | 0.17 |
| fused 310669 vs T=1 | +1.67 pp (+22) | [-1.9, +5.2] | 0.36 |
| fused 310669 vs T=0.2 | +1.06 pp (+14) | [-2.5, +4.6] | 0.56 |
| fused 279126 vs fused 310669 | +0.53 pp (+7) | [-3.0, +4.1] | 0.77 |

**Answer: not shown to be significant.** A paired test could be more sensitive. For p<0.05 against T=0.2, 279126 would need at most about 115 questions (8.7%) to change correctness in either direction; against T=1, at most about 219 (16.6%). That needs per-question outputs, and **they were probably never saved**: no launcher in `/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse` at `375e850` or `4b06213` passes `--log_samples` [C]. A paired test therefore needs a re-run with sample logging on.

Four caveats to state openly:

1. **Suppression confound [C].** All three single-model controls used `begin_suppress_tokens=[126081;126348]`; the fused runs had no suppression (the TSE sampler only gained it on Oct 15, `340d9e7`).
2. **It is not multi-model evidence.** Both members are the same checkpoint. A positive temperature never changes which token is most likely, and an average of two such distributions keeps the same top token. On a given canvas the fused model proposes the *same tokens* as LLaDA alone; only the *order of commitment* changes. The research plan calls this a "scheduling control" [D].
3. **Single-model ranking changes do as well.** On Sep 19 one LLaDA with `max_top2_prob` ranking scored 70.20% with half the token and step budget. Different block size and length, so not a controlled comparison.
4. **It costs two forward passes** in the implementation, though one pass would give the same logits for identical weights [I].

What the two fused runs do show: they differ in commit score (JS-weighted, then confidence only) and land within 7 questions of each other. JS agreement ranking gave no visible benefit in the same-model setting.

Safe wording: "Temperature fusion of a single checkpoint was the highest of the four settings in that study by 1 to 2.5 points, within noise, and works by changing commit order."

#### (b) LLaDA-MoE Instruct + Instruct-TD: 39.27%

- One run, 283167, 518/1,319, strict 25.47. Committed config: alpha=0.5, T=1/1, 512/128/32, no suppression [C `48d2d8b`]. W&B did not log steps or batch size, so the executed values are not independently confirmed.
- **No standalone baseline for either MoE checkpoint exists** in the four W&B exports, the ledger, the docs or `.logs`. I searched all of them.
- The run is therefore **uninterpretable**: 39.27% could mean fusion hurt, or that these checkpoints score low under this harness, prompt and schedule. `19b0ffe` later changed the config to 64 steps and batch 4, but no second run is recorded.
- It is the only run here with *two genuinely different models sharing one tokenizer*, which is the cleanest test of the thesis title. **Recommended fix: two standalone runs (each MoE checkpoint alone, same settings).**

#### (c) Early CTCA: 5.31 -> 1.21 -> 38.29

| Step | What changed | What we can say |
|---|---|---|
| 290383 (5.31) | First full run: Procrustes map with sparse top-64, 32 steps | Broken. Dream's logits were fused **one position off** [C] |
| 297137 (1.21) | 32 -> 64 steps; Procrustes -> relative-anchor map with all shared anchors; probably also consensus -> confidence ranking | **Still broken by the same bug.** At least two changes at once, so the drop has no clean cause |
| 310652 (38.29) | All settings recorded in W&B are the same as 297137. `54bfbd0` added the Dream right shift and native `position_ids` | Started 14:27 local, 18 minutes after that commit (14:09). The shift fix is the main cause [I, strong] |

The bug: Dream predicts the token for position *i* at output position *i-1*. Its own sampler shifts the logits before use; CTCA did not until `54bfbd0`. The commit also touched `relative.py` (22 lines), so the attribution is strong but not a one-line ablation.

Two uncertainties. Run 297137 started on Oct 6, *before* `d8c6b0b` was committed (Oct 7), so it used uncommitted code. And the master of 290383 is unknown: the config was LLaDA-master at `19b0ffe` and Dream-master at `c097d0c`, and the run matches neither exactly (384 tokens with 32 steps).

**Reading 38.29:** it is -2.27 pp vs native Dream (p=0.23, consistent with no change) and **-17.13 pp vs native LLaDA** at the same token/step budget (CI [-20.9, -13.4], p<1e-17). The first valid full-benchmark CTCA result was clearly worse than the better single model.

#### (d) Why did the native baselines move so much?

**LLaDA: 55.42 -> 67.55 -> 70.67 -> 55.00**

| Score | n | Setting | Reason |
|---:|---:|---|---|
| 55.42 | 1,319 | 384/64/32 | About 5 steps per 32-token block, so 6 or more tokens committed per step |
| 67.55 | 1,319 | 512/128/32 | 8 steps per block, 4 tokens per step: **+12.1 pp** (p<1e-9) |
| 70.67 | 300 | 512/128/32 | Same schedule on the first 300 questions; within noise of 67.55 |
| 67.00 / 67.70 | 300 / 1,319 | 256/64/16 | Also 4 tokens per step |
| 55.00 | 300 | 512/128/32, **entropy** ranking | Ranking rule alone: **-15.7 pp** (212 vs 165, p<1e-4) |

The pattern is that *tokens committed per step* and *ranking rule* matter more than any ensembling effect seen in this phase [I for the mechanism; the numbers are measured]. A comparison is only fair when both are matched.

**Dream: 40.56 -> 9.33 -> 7.33 -> 56.67 -> 61.33 -> 64.33**

| Score | n | Prompt | Decoding | Suppression |
|---:|---:|---|---|---|
| 40.56 | 1,319 | 5-shot | entropy, 384/64, greedy | none |
| 9.33 | 300 | 5-shot | maskgit_plus, 512/128, greedy | **on** |
| 7.33 | 300 | 0-shot | maskgit_plus, T=0.1 | **on** |
| 10.00 | 300 | 0-shot | entropy, T=0.1 | **on** |
| 56.67 | 300 | 0-shot | maskgit_plus, T=0.1 | off |
| 61.33 | 300 | 0-shot | alpha=0 through CTCA, block-wise, greedy | off |
| 64.33 | 300 | 5-shot | block-wise 256/64/16, greedy | off |

The controlled pair is 323687 vs 248130: 22 -> 170 of 300 when `begin_suppress_tokens` was removed (hardware also changed). On the first 32 questions the factorial is three-quarters filled:

| First 32 questions | Suppression on | Suppression off |
|---|---:|---:|
| batch 8 | 2/32 | 20/32 |
| batch 1 | 15/32 | **not run** |

So suppression was the main fault, and it interacted with batching. Batch size alone (2 -> 15) also helped a lot, and the missing cell means the two effects cannot be fully separated. In the failed run, 20 of 32 outputs repeated the question suffix and 5 were empty [D]. Likely mechanism [I]: Dream fills the whole 512-token canvas at once, so blocking EOS commits forces it to commit other text in positions that should be padding. LLaDA works block by block, which limits the damage: it scored 70.67 with the same rule.

**Consequence for the thesis.** On Oct 16 the Dream-master ensemble (51.00) looked 42 points better than Dream alone (9.33). That "gain" came from a broken baseline and must not be quoted.

#### (e) Do the alpha=1 and alpha=0 endpoints match the standalone models?

At alpha=1 the fused distribution is LLaDA's; at alpha=0 it is Dream's. This checks that the CTCA code adds no error of its own.

| Task | Native | Endpoint | Verdict |
|---|---:|---:|---|
| GSM8K-300 LLaDA | 212 (strict 139) | 209 (strict 133) | **Close** (-1.0 pp, p=0.79), but not identical |
| HumanEval LLaDA | 32/164 | 32/164 | **Same total** |
| GSM8K-300 Dream | 170 (T=0.1 sampling, whole canvas) | 184 (greedy, block-wise) | Not a like-for-like test; +4.7 pp, p=0.25 |
| HumanEval Dream | **54/164** | **32/164** | **Does not match: -13.4 pp, p=0.006** |

- The LLaDA side is sound. `647f4be` also added a one-prompt exact-equivalence check; the ledger says it passed [D]. I cannot check question-level agreement because the native samples are inaccessible.
- **The alpha=0 endpoint is not native Dream.** CTCA forces LLaDA-style 32-token blocks onto Dream, which natively decodes the whole canvas. On HumanEval both runs used 768/192, the same always-on suppression (151643) and greedy decoding. The known differences are the block schedule, the sampler and batch size 8 vs 4.
- **Consequence:** the HumanEval ensembles look near-neutral against the alpha=0 endpoint (29 vs 32) but are far below native Dream (29 vs 54, -15.2 pp, p=0.0015). Report the native number too.

#### (f) New finding: a request-cache bug probably affected the Oct 16-21 ensembles

Two GSM8K-300 runs meant to differ only in Dream's prompt (5-shot vs 0-shot) have identical flex (119), strict (40) and last-batch mean answer length (2950 characters). That is very unlikely over 300 long generations if the prompts really differed. The code offers an explanation [C, `72f2b2c`]:

- `ctca_parity_eval.sh` passed `--cache_requests true`. lm-eval then reuses saved prompts, keyed on task, shot count, chat-template flag and the *master* tokenizer.
- The auxiliary prompt lives only in an in-memory dictionary filled while prompts are being built. On a cache hit it stays empty, and `self._auxiliary_chat_prompts.get(context, context)` **silently falls back to the master's prompt**.
- The native LLaDA run (314694) and native Dream runs (314638) ran earlier with the same flag and would have created entries with the same key, if they shared a filesystem [I].

If so, Dream was reading LLaDA-formatted text (or the reverse) in **317542, 323688, 323689 (both), 323690 and 327582**. I cannot confirm it because those logs are inaccessible. **Check:** in those `.err` files, a line `Building contexts for gsm8k_cot` means the prompts were built correctly; its absence supports the bug.

**Runs from Oct 28 on are not affected:** the flag is gone from the CTCA launcher by `7a08b62`, and that line is present in all ten GSM8K-300 and all four HumanEval logs [V]. `78f16d4` then disables request caching in code.

---

### P2.4 Commits in order: objective, method, outcome

#### P2.4.1 Paired sampler and fusion rule (Sep 25)

| Commit | What it did | Result |
|---|---|---|
| `f9f058b` | `TSESampler`: both models run on one shared canvas; tokens still committed from Model A. Requires equal vocabularies | none recorded |
| `037f31e` | Two-GPU smoke script: LLaDA-8B-Base + Instruct, 16 tokens | none recorded |
| `d12dec7`, `7f0c477`, `10f85b3` | Conda activation fixes | n/a |
| `c5709da` | Smoke at 64/64/64; logs all active positions | none recorded |
| `b65538a` | Option to commit from Model B (Instruct) | none recorded |
| `b9ccaa8` | **The core method** (below), with tests | none recorded |
| `8a1e914` | Excludes some GPUs | n/a |
| `d645794` | Three weighting modes (below) | none recorded |
| `05b50dc` | Smoke scripts for the modes | none recorded |
| `ec2a958`, `48c63af` | Full GSM8K launchers: LLaDA baseline vs Base+Instruct TSE; schedule becomes 512/128/32 | only the baseline has a score (67.55) |
| `0009332` | Progress bar | n/a |

**Method (`b9ccaa8`):**

- p_i = softmax(logits_i / T_i); fused = alpha p_A + (1-alpha) p_B
- JSD = H(fused) - [alpha H(p_A) + (1-alpha) H(p_B)]; agreement = 1 - JSD / H(alpha), clamped to [0,1]
- commit score = max_v fused(v) x agreement; take the top-scoring masked positions in the block

**Weighting (`d645794`):** *static* (fixed alpha); *online entropy* (one weight per step from each model's mean entropy); *per-token margin* (a weight per position from top1 - top2).

**Gap to disclose:** no benchmark score exists in this phase for online-entropy weighting, per-token-margin weighting, or the LLaDA Base + Instruct pair. They were implemented, tested and given launchers only.

#### P2.4.2 Same-checkpoint temperature fusion and MoE (Sep 26-28): `375e850`, `48d2d8b`

- *Why:* the simplest possible ensemble, with no tokenizer problem, to test whether probability fusion helps at all [I].
- *Result:* section P2.3(a) and 2(b).

#### P2.4.3 Cross-tokenizer alignment v1 (Sep 28 - Oct 7): `058a6c9`, `19b0ffe`, `c097d0c`, `d8c6b0b`

*Why:* LLaDA and Dream have different vocabularies and different token boundaries, so distributions cannot be averaged directly.

*Method:* (1) **Canvas view.** Decode the master's committed text, re-tokenize it for the auxiliary model, and turn each master mask into one auxiliary mask. (2) **Spatial alignment.** An overlap matrix moves auxiliary predictions onto master positions. (3) **Vocabulary projection.** Map auxiliary token probabilities into the master's vocabulary.

| Commit | Projection | Other |
|---|---|---|
| `058a6c9` | Orthogonal Procrustes on up to 3,000 shared-string anchors, softmax(cos/0.05) | 512/128/32, LLaDA master |
| `19b0ffe` | Same, reduced to top-64 | caching, batching, timers |
| `c097d0c` | 10,000 anchors | Dream master, 384/64; three sandboxes |
| `d8c6b0b` | **Relative anchors**: describe each token by its similarity to all shared tokens, then match profiles | **Commit score becomes fused confidence only**; JS kept as a diagnostic |

*Result:* 5.31% and 1.21%. The one-to-one mask rule is a structural weakness: one LLaDA token can need two Dream tokens.

#### P2.4.4 Correctness fixes and matched baselines (Oct 13-15): `54bfbd0`, `659cc74`, `1e09274`, `4b06213`, `d2953e9`

- `54bfbd0`: Dream right shift, native position IDs, and a native-vs-CTCA logit parity check (tolerance 1e-4). I found no saved parity output.
- `1e09274`: native Dream and LLaDA configs at the CTCA budget. `4b06213`: the experiment ledger. `659cc74`: progress logging. `d2953e9`: an alignment demo using BERT and GPT-2 (illustrative only).
- *Result:* 38.29 vs 40.56 (Dream) and 55.42 (LLaDA).

#### P2.4.5 Parity suite, suppression and master choice (Oct 15-18): `340d9e7`, `92e667b`, `ebf9f66`, `b5843ee`, `174c0da`, `15dbbdb`, `4855af7`, `647f4be`, `771d6ba`, `b9f28a7`, `72f2b2c`

- *Why:* put native and ensemble runs on identical 512/128 budgets, and test which model should own the canvas.
- *Result:* Dream-master 51.00, LLaDA-master 39.67, against LLaDA 70.67. HumanEval Dream-master 16.46 vs Dream 32.93.
- `b9f28a7` lowered ptb to 0.1: LLaDA-master **39.67 -> 7.00** (119 -> 21). Sharpening Dream magnified the projection error described in section P2.4.7. Note C applies, but the collapse was reproduced later with correct prompts (350510: 26/300).
- `15dbbdb` wrote the nine-question research plan (`experiments/ENSEMBLE_RESEARCH_PLAN.md`, later removed. Read it with `git show 15dbbdb:experiments/ENSEMBLE_RESEARCH_PLAN.md`).

#### P2.4.6 Entropy ranking and Dream diagnosis (Oct 26-27): `8c991fa`, `563ecbd`, `3c1f489`, `7a08b62`, `c98b5b9`

- *Hypothesis:* low entropy is a better commit signal than top probability.
- *Result:* **it was worse for LLaDA and the ensemble.** LLaDA 212 -> 165; ensemble 21 -> 10; Dream 22 -> 30 (n.s., both broken by suppression). The docs list this study as planned; W&B has all three results. The LLaDA drop agrees with the Sep 19 run (68.92 -> 63.00).
- The code commits are dated Oct 26, after the runs (Oct 21), so the runs used uncommitted code.
- *Dream diagnosis:* section P2.3(d).

#### P2.4.7 Finding and fixing the projection fault (Oct 27-30): `bcfbc22`, `65314d6`, `0f79748`

*Why:* after Dream was repaired alone, LLaDA-master was still at 26/300. The team stopped running benchmarks and traced individual tokens.

**Diagnosis:**

- 81/300 LLaDA-master responses contain five or more consecutive "and"; 53/300 contain a digit run of 15 or more [V, recomputed].
- Dream's plain space token mapped to LLaDA's " and" with weight 0.9994 [D].
- Dream's "centimeters" mapped to "kilometers" with weight 0.99998 [D].
- Only about 68% of tokens that exist identically in both vocabularies mapped to themselves (56,867 of 82,790) [D].

**Fix (`0f79748`, `exact_shared`):** if the same token string exists in both vocabularies, map it straight to itself, and use relative anchors only for the rest.

**Two-question trace (selected examples, not accuracy):**

| Run | ptb / map | " and" commits (candle / Janet question) |
|---|---|---:|
| 350507 | 0.1 / old | 16 / 91 |
| 351805 | 1.0 / old | 1 / 5 |
| 351988 | 1.0 / exact-shared | 0 / 0 |

Most of the " and" loops disappeared with ptb=1.0 alone; exact-shared removed the rest. Doc 0 (Janet) is still wrong under LLaDA-master. The Dream-master version of doc 0 went from 8 to 800 (gold 18), so a cleaner map does not guarantee a better answer.

**GSM8K-300 effect [V, paired]:**

| Master | Before (ptb .1, old map) | After (ptb 1, exact-shared) | vs its own endpoint | p |
|---|---:|---:|---|---:|
| LLaDA | 26 | **187** | 209: +32 / **-54** | 0.023 |
| Dream | 139 | **194** | 184: **+59** / -49 | 0.387 |

Two factors changed at once. The older run 323689 (ptb 1.0, old map, 119/300) suggests both mattered: about 26 -> 119 from temperature and 119 -> 187 from the map. That split is indicative only, because of note C.

#### P2.4.8 Tuning and JS ranking (Nov 4-18): `841f98a`, `7598fd2`, `3e85e18`

| Change | LLaDA-master | Dream-master | Conclusion |
|---|---|---|---|
| Tuned map temperatures | 187 -> 183 (+2/-6, p=.29) | 194 -> 197 (+4/-1, p=.38) | No effect |
| JS-weighted commit ranking | 183 -> 171 (+44/-56, p=.27) | 197 -> **174** (+37/-60, **p=.025**) | Hurts or neutral |

JS ranking also raised corrupted outputs: responses with a digit run of 15 or more went from 7 to 18 (LLaDA-master) and 5 to 17 (Dream-master) [V, my measurement]. A plausible reading [I] is that both models agree strongly on repeating an easy token. The two arms ran from different uncommitted checkouts, and LLaDA-master also on different hosts [D].

**`relative_distribution` projection:** compares probability-weighted anchor profiles instead of using a fixed token table. Tested on one question (doc 23, gold 8). All three variants (sparse, 2,048 anchors, **all anchors, job 368893**) give the same wrong text: "...2 cm*5 = 10 cm. The answer is 10." [V]. The 368893 result is not in the docs. n=1, so no conclusion beyond "no change here".

**HumanEval with exact-shared:** 21 vs 32 (LLaDA, +6/-17, p=.035) and 29 vs 32 (Dream, +19/-22, p=.76) [V, paired]. No gain. See 2(e) for why the Dream endpoint is too low.

#### P2.4.9 Replays, spans and the master gate (Oct 30 - Nov 20): `7598fd2`, `3e85e18`, `25df7ff`

- **Replays at batch size 1 do not always reproduce batch-8 answers [V].** Ensemble replays matched for docs 23, 9, 3 and 6 and failed for 18, 11, 13, 15, 5 and 19: **4 of 10**. Endpoint replays matched 2 of 6 (docs 23 and 18). Small numerical differences change the trajectory, so single-question stories are fragile.
- **Native span rescoring (354090):** the correct " centimeters" ranked first by mean log-probability but not by sum, and the slot was blocked by an earlier commit [D]. Lesson: local fixes arrive too late once neighbouring tokens are fixed.
- **Master gate** (use fusion only when the models agree). On 13,824 traced positions, a JS threshold of 0.4 falls back to the master at 9,343 positions but changes only **24 of 3,072** selected tokens [V]. Gating mostly blocks cases that did not matter.
- **Live one-token swap (422949):** doc 1 correct either way, doc 2 wrong either way [V]. n=2. Job 421810 hit its time limit.

#### P2.4.10 Commit-action study (Nov 20-24): `25df7ff`

*Why:* averaging probabilities had not worked, so test every other place where two models could interact. See section P2.6.

---

### P2.5 Why the CTCA ensembles lose (my analysis of saved samples)

Questions are grouped by whether each *single model* (endpoints 350508 and 352165) got them right. Cells show how many the ensemble got right.

| Ensemble | Both right (138) | LLaDA only (71) | Dream only (46) | Neither (45) | Total |
|---|---:|---:|---:|---:|---:|
| 352346 LLaDA-master | **105** | 50 | 22 | 10 | 187 |
| 352347 Dream-master | **111** | 49 | 24 | 10 | 194 |
| 368727 LLaDA, tuned | **104** | 49 | 21 | 9 | 183 |
| 368728 Dream, tuned | **114** | 48 | 25 | 10 | 197 |
| 415139 LLaDA, JS rank | **98** | 42 | 21 | 10 | 171 |
| 415140 Dream, JS rank | **103** | 41 | 21 | 9 | 174 |

**The central problem is damage, not a lack of diversity.** The best ensemble (197) loses 24 questions that *both* models solve alone. It would have reached 221, above LLaDA's 209, had it kept them.

The same pattern holds in the 768-question replication: fused keeps 369 of 454 both-right questions (loses 85). Dream sampled twice, a similar compute budget, keeps 418 (loses 36).

Caveat: any change of trajectory loses some questions through sampling variation. The 36 lost by two-sample Dream is a rough estimate of that floor; fusion loses more than twice as many.

---

### P2.6 Commit-action, reconciliation and gated-JS pilots (Nov 20-24)

Setup: TIE-style scaffold, zero-shot, 256/128/16, 16 answer slots, bs1. Test-split use: 0-31 pilot, 32-199 fit, 200-299 validation. Questions 300-1318 were reserved and never used by this study [D]. Later pilots use the *training* split.

| Study | n | LLaDA | Dream | Result | Conclusion |
|---|---:|---:|---:|---|---|
| Relay (models take turns) 423696 | 32 | 20 | 22 | 20 | No gain |
| Swap after generation 423748 | 32 | 20 | 22 | 20 | No gain |
| Span policy 423785/6 | 168 + 100 | 120 / 76 | - | 0 wins, 0 losses | Never triggers usefully |
| Shared-canvas position swaps 424098/9 | 168 + 100 | 120 / 76 | 120 / 68 | 2 and 4 recoverable; selector net 0 | Recoveries exist but cannot be identified |
| Action fusion, wide 424501/2 | 168 + 100 | 120 / 76 | - | fit 118 for every rule; validation 74 / 76 / 77 (LLaDA-only / Dream-only / fused scoring) | Noise |
| Final-answer verifier 426502/3 | 168 + 100 | 120 / 76 | 120 / 68 | fused 122 / 77 | Within noise |
| Same, answer-only 426545/6 | 168 + 100 | 120 / 76 | 120 / 68 | fused 120 / 77; Dream verifier 123 / 78 | Within noise |
| Short lookahead 428334, 426575 | 168 + 100 | 120 / 76 | - | 119 / 78 | Within noise |
| Short lookahead, **fresh** 428416 | 192 | 144 | - | 143 | Validation gain did not hold |
| Peer block proposals 428581 | 32 | 20 | 22 | 3 recovered, 3 harmed (oracle 23) | No net gain |
| Exact-text fusion 428609 | 32 | 20 | 22 | token 18, position 21, both 20 | Changing *tokens* is worse than changing *order* |
| Commit support 430959 | 32 | 26 | 24 | **fused-rank 28**, support 26, Dream x2 26 | Promising, so replicated |
| **Replication 431372** | **768** | **575** | **560** | **fused 551**, Dream x2 556 | **Not replicated** |

**Replication detail [V, paired].** Rule frozen before the run; new training questions.

| Fused (551, 71.74%) vs | Diff | 95% CI | Gains / losses | p |
|---|---:|---:|---:|---:|
| LLaDA (74.87%) | -3.13 pp | [-6.90, +0.78] | 103 / 127 | 0.129 |
| Dream (72.92%) | -1.17 pp | [-4.95, +2.60] | 104 / 113 | 0.587 |
| Dream x2 (72.40%) | -0.65 pp | [-4.43, +3.13] | 110 / 115 | 0.790 |

Oracle over the two models: 681/768 (88.7%). Fused cost is 94.6% of two-sample Dream, so the budget comparison is fair.

#### P2.6.1 JS-gated periodic fusion

The owner model decodes normally. Every few steps the peer is consulted, and its distribution is mixed in only if the two are close (normalized JS <= 0.20, shared mass >= 0.5). "Selective" consults the peer only when owner confidence is below 0.80.

| Run | n | Owner alone | Peer alone | Ungated | Gated | Selective | Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|
| 432695 LLaDA owner | 32 | 24 | 25 | **21** | 25 | - | 29 |
| 432899 LLaDA owner | 64 | **54** | 48 | - | 52 | 52 | 60 |
| **432963 Dream owner** | 64 | 48 | **54** | - | 47 | **47** | 60 |

**432963 was still "running" in the docs; I computed it from `trajectory.jsonl` [V].** Selective 47/64 = 73.4%: +3/-4 vs Dream, +6/-13 vs LLaDA (p=0.17). lm-eval printed the same 0.7344. No `report.json` was ever generated.

- **The gate prevents damage.** Token changes fell from 630 (ungated) to 24 (gated) at n=32, and accuracy rose from 21 to 25.
- **It also removes the benefit.** Gated runs change 24 to 61 tokens in total and never beat the better single model.
- **Selective calling saves compute for the same output.** All 64 texts are identical to always-call in both directions. Peer forwards fall 65.8% (LLaDA owner) and 45.1% (Dream owner). This efficiency result is solid, though it is an efficiency gain on a method with no accuracy gain.

#### P2.6.2 Alignment and reconciliation

| Study | Result | Conclusion |
|---|---|---|
| Toy position matching | Solves local swaps (7/7 in-window pairs); fails at a +5 offset and with an overconfident peer (4/8) [D] | Works only in easy cases |
| Real traces, 1,440 reference pairs | Window +/-4 matching finds **44**; assuming the same index finds **1,089** [V] | Semantic position matching does not work here |
| Reconciliation 431131 / 431454, 19 gaps | LLaDA 17, Dream 16, joint **18**, at 110-152 vs 27 forwards | +1 gap for 4 to 6 times the compute |
| Confidence gate at 0.8 | 14/19, stalls on all 3 passages | Too strict |
| 18 written passages, 44 gaps (432583) | Every method 44/44 | Too easy to tell methods apart |
| 45 archived real conflicts (432656) | Pilot block-end: owner 15, joint 17 of 24. Fit: owner **12**, peer 10, joint 11 of 16. Validation: 3 of 4 for all | No consistent benefit |

---

### P2.7 What worked

1. **Two real bugs were found and fixed** (Dream logit shift; exact-shared projection), each followed by a very large recovery: 1.21 -> 38.29 on the full set, 26 -> 187 on 300.
2. **The LLaDA alpha=1 endpoint matches native LLaDA** closely on two tasks, so the CTCA pipeline is not itself harmful on that side.
3. **Complementarity is measured**: 255/300 (85%) and 681/768 (88.7%) oracle, against best single models of 69.7% and 74.9%.
4. **JS gating prevents most harmful changes**, and selective calling cuts peer compute with identical outputs.
5. **Same-checkpoint temperature fusion was directionally positive** twice. Not significant.
6. **Method discipline improved**: ledger, matched endpoints, held-out splits, a frozen replication that was reported although negative.

### P2.8 What did not work

1. **No setting significantly beat the best single model.** On GSM8K-300: 197 vs 209 (endpoint) or 212 (native).
2. JS agreement as a commit-ranking signal (Dream-master -23 questions, p=.025).
3. Entropy as a commit-ranking signal (LLaDA -47 questions).
4. Tuning projection temperatures (8 and 5 labels changed).
5. HumanEval ensembles: 12.8-17.7% vs 32.9% for native Dream.
6. Relay, span swaps, verifiers, lookahead and peer proposals: all within noise on validation or fresh data.
7. The fused-rank rule at n=32 did not replicate at n=768.

### P2.9 How this led to Phase 3

- The replication ended the search for small decoding tricks. `25df7ff` rewrote the research plan and `78f16d4` (Nov 24 18:35) simplified the system.
- `78f16d4` replaced the projection with **decoded-text matching**, allowed a multi-token match to vote through its first piece, kept anchors only as a fallback, and standardized on greedy 256/64/16 with 5-shot prompts for both models.
- This removed the main confounds of this phase: unequal prompts, unequal schedules, suppression and request caching.
- First results are in section P2.2.4. The Dream-master lead of 5 questions motivated the full-benchmark runs.

---

### P2.10 Discrepancies and open uncertainties

1. **Docs lag the results.** The ledger at `25df7ff` marks as planned or running several finished runs: 312127, 314638 and 314694 (scores), 317542, 317552, 323688, 323689, 327581, 327582, 350508, 350510, 350512, 432963. W&B or disk has the values above.
2. **Request-cache bug (2f):** strongly suggested by code and identical metrics; not confirmed.
3. **Raw files for runs before Oct 28 are unreadable to me** (`/home/sarthak.malla`), so section 2.2.1, P2.2.2 and the October rows of P2.2.3 and P2.2.5 rest on W&B totals. No paired tests are possible there.
4. **Uncommitted code.** Runs 297137, 327581/2 and most later jobs ran from dirty checkouts, so commit attribution is approximate.
5. **Strict EM is not a reasoning measure here.** Dream alone gets 2/300 strict and the ensemble 145/300, because LLaDA's 5-shot prompt teaches the "The answer is" format.
6. **Flexible EM has formatting errors.** Counting numerically equal answers: LLaDA endpoint 219, 352346 196, 352347 203, 368728 204, Dream endpoint 186 [V]. The ranking does not change.
7. **Unequal prompts** in the Oct 28 - Nov 17 GSM8K-300 runs: LLaDA 5-shot, Dream 0-shot.
8. **HumanEval scores are low for all arms** (12.8-32.9%) and use a different harness from published numbers. Do not compare them with papers.
9. **Published TIE result** (83.62% vs 78.77%, cited in the plan) uses a different LLaDA version and is not comparable.
10. **`/home/juan.guevara/naruto/dllm-epiplexity/.logs/tie-gsm8k32/`** holds only an empty run folder (423182): no result recorded.
11. **`latest`/`n-samples` fields** in some lm-eval JSONs show 1,319 or 7,473 although 32, 64, 300 or 768 were run; use the effective count.
12. MoE run: steps and batch size taken from the config, not from W&B.

#### Cheap follow-ups that need no GPU

- Look for `Building contexts` in the `.err` files of 317542, 323688, 323689, 323690 and 327582.
- Generate `report.json` for 432963.

#### Follow-ups that need GPU time (for you to decide)

- Each LLaDA-MoE checkpoint alone.
- The temperature study with `--log_samples` and suppression matched in all arms (including LLaDA T=1 **without** suppression at 512/128/32, the missing control for 2(a)).
- Dream, batch 1, suppression off (the missing cell in 2d).

---

### P2.11 On-disk index (`/home/juan.guevara/naruto/dllm-epiplexity/.logs`)

No image files dated in this phase were found (searched six levels deep). The visual artifact is `/home/juan.guevara/naruto/dllm-epiplexity/.logs/ctca-gsm8k300-question-audit-20261104/browse.html`.

| Folder | Content | Section |
|---|---|---|
| `ctca-gsm8k300-dual-master-nosuppress-v1` | 350508, 350510, 350512 | 1.3, 3.7 |
| `ctca-gsm8k300-dreammaster-a0-endpoint-v1` | 352165 | 1.3, 2e |
| `ctca-gsm8k300-dualmaster-exactshared-ptb1p0-v1` | 352346, 352347 | 3.7 |
| `ctca-gsm8k300-dualmaster-sparse-at0p03-pt0p10-v1` | 368727, 368728 | 3.8 |
| `ctca-gsm8k300-dualmaster-jsrank-at0p03-projtemp0p10-v1` | 415139, 415140 (414544/5 stopped while loading models) | 3.8 |
| `ctca-gsm8k300-question-audit-20261104` | `report.md`, CSV and HTML of every question for 352346/7 | 4 |
| `ctca-humaneval-exactshared-v1` | 369394-369397 | 1.5 |
| `ctca-gsm8k2-fulltrace`, `-ptb1p0`, `-exactshared`, `ctca-gsm8k2-dreammaster-exactshared` | Two-question traces 350507, 351805, 351988, 352151 | 3.7 |
| `ctca-gsm8k4-benchmark-replay-20261029`, `ctca-gsm8k2-gain-replay-20261104`, `ctca-gsm8k4-balanced-ensembletrace-20261104` | Batch-1 replays | 3.9 |
| `ctca-gsm8k4-native-span-rescore-*`, `-conditional-span-*`, `-span-budget-*`, `ctca-span-budget-validation`, `ctca-conditional-span-validation` | Span rescoring and prepared inputs | 3.9 |
| `replay-validation`, `surface-validation` | Prepared prompts and commands only; no results | - |
| `ctca-gsm8k4-anchor-projection-temp-sweep-20261104` | Map temperature sweep on cached traces; the unit error was fixed only at 0.2 and gave " cm" [D] | 3.8 |
| `ctca-gsm8k4-relative-distribution-20261104` | 368807, 368808, 368893 | 3.8 |
| `ctca-toy4-mastergate-20261118`, `ctca-gsm8k6-offline-mastergate-20261118`, `ctca-gsm8k2-live-one-step-ablation-20261118` | Gate studies | 3.9 |
| `mdlm-gsm8k-llada-dream-commit-actions` | All section P2.6 studies | 5 |
| `ctca-toy-position-correspondence-20261123`, `ctca-gsm8k6-llada-dream-position-topk-20261123` | Position matching | 5.2 |
| `ctca-llada-dream-*reconciliation*`, `ctca-llada-dream-real-conflict-audit-20261124` | Reconciliation | 5.2 |
| `ctca-gsm8k-*-periodic-js-*`, `ctca-gsm8k-*-selective-js-*` | 432695, 432899, 432963 | 5.1 |

Failed attempts [V .err]: 347215, 347392, 347224, 347226, 347229 and 347395-7 (`trl` missing); 348731, 348735, 348736 (no usable GPU); 348737 (`peft`/`transformers` mismatch); 351424 (CPU binding); 367862 and 367881 (GPU out of memory, first per docs); 421810 (time limit).

---

## Phase 3. Two tokenizers, four benchmarks: CTCA at full scale (24 November to 27 December)

**Where.** `/home/juan.guevara/naruto/dllm-epiplexity`, branch `dllm-ensemble`. Log paths in this chapter are inside `/home/juan.guevara/naruto/dllm-epiplexity/.logs/`.

### P3.1 Ten-line summary

1. CTCA lets LLaDA-8B-Instruct and Dream-7B-Instruct, which have different tokenizers, be fused at every denoising step. It runs end to end on four benchmarks. That is an engineering result.
2. **In no complete, fairly controlled comparison does CTCA significantly beat the best single model.**
3. The report's **"+9.15 points on HumanEval" does not survive its control.** With LLaDA's early-EOS problem fixed the same way in both arms, LLaDA alone gets 56/164 (34.15%) and CTCA gets 55/164 (33.54%).
4. **GSM8K, matched 0-shot/256 steps/block 16:** CTCA 76.50% and 75.59%, LLaDA alone 78.24%, Dream alone 82.56%. CTCA is clearly below Dream. The gap to LLaDA is within noise.
5. **MBPP is missing from both .tex reports, and it is negative:** best CTCA 37.4%, Dream alone 45.8% (p=0.00016).
6. **MATH500 is the best surviving positive.** LLaDA-led CTCA beats LLaDA alone, 99→162 of 500 by Math-Verify (p≈1e-8), and the answers have similar lengths. But the Dream baseline there answers with a median of 2 characters, so "beats the strongest standalone" is not a clean claim.
7. **New finding: a projection defect.** One model's "I am finished" token is translated into junk text in the other's vocabulary. `<|eot_id|>` (LLaDA) becomes `" Iterate"`. `<|endoftext|>` (Dream) becomes `"。\"`. It affects up to 43% of outputs in one run.
8. **The decoding schedule moves the score more than fusion does.** Going from one 256-token block to 16-token blocks adds 9.8 to 11.3 points to CTCA on GSM8K.
9. The two December fixes (`stable3`, `entropy_75_uniform70_80`) lost accuracy on GSM8K and saved no meaningful compute there.
10. SA-CTCA (span-aware alignment) is about 3× slower than C0. On 128 questions it is not distinguishable from C0 (84 vs 81), and it is below LLaDA alone (94).

---

### P3.2 Method, precise enough for the committee

#### P3.2.1 TSE (the thesis core)
At each denoising step both models score every masked slot. The distributions are averaged and the most confident slots are committed:

- `P_fused(i) = α P_master(i) + (1−α) P_aux→master(i)`, with **α = 0.5 in every Phase 3 run**
- confidence `S(i) = max_v P_fused(i, v)`; commit the top `K_t` slots, `K_t` fixed by the schedule
- Temperature 0, low-confidence remasking, no stochastic transfer, BF16, model-native chat templates.

`online_entropy` and `per_token_margin` weights exist in the code. Neither was evaluated in Phase 3.

#### P3.2.2 CTCA projection ("C0")
Code: `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca_sampler.py`, `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/projection.py`, `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/aligner.py` (rewritten in `78f16d4`).

- One model is the **master**. It owns the canvas and is the only one that commits tokens.
- Committed master text is decoded and retokenized for the auxiliary. Each open master slot becomes exactly one auxiliary mask.
- **Position mapping:** `Ω_ij = |I_i ∩ J_j| / |I_i|` (interval overlap).
- **Vocabulary mapping, three routes in order:**
  1. *Exact:* the auxiliary token decodes to the same string as one master token.
  2. *Lossless multi-token:* the string splits into L master tokens. The mass goes to the **first** piece, and only if the next L−1 slots are still masked.
  3. *Relative anchor (fallback):* each token is described by its softmax similarity to anchor tokens shared by both vocabularies (temperature 0.01). Mass is spread over the top-k most similar master tokens (temperature 0.05). k=64, or k=32 in the 0-shot runs.
- Rows are renormalized.
- Measured table sizes ([V], cache metadata in `.cache/ctca/decoded_relative_sparse_topk_v42_*.pt`): 82,790 anchors. 69,561 Dream IDs have no exact LLaDA match. 44,243 LLaDA IDs have no exact Dream match.

#### P3.2.3 CTCA union
Code: `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca_union_sampler.py` (`31a0798`).

- No master vocabulary. Slots hold **text**. Each model proposes its top 32 strings, up to 3 native tokens long.
- A string's support in each model is the geometric mean of its token probabilities. The score is `α·s_a + (1−α)·s_b`.
- A commit must be re-encodable by both models. End-of-text is an explicit shared symbol (`_Control.END`), so it does not have the leak in section P3.5.

#### P3.2.4 SA-CTCA (designed 18 Dec, committed 29 Dec)
Hypothesis ([D], `SA-CTCA/01`): equal mask counts do not mean the same slot refers to the same piece of the sentence.

- Find short spans that decode to identical text (top-32 seeds, ≤3 tokens, beam 16, ±3 slots).
- Pick a monotonic alignment by dynamic programming. Match quality `C = sqrt(q_m^{1/r} · q_a^{1/s})`, reward `(r+s)(C−0.5)`.
- Fuse with `λ = w_a·g·min(Z_m, Z_a)`. Unmatched slots stay master-only.
- Planned ladder: C1 (same index, 1:1), C2 (same start, greedy), C3 (DP, fixed weight), C4 (DP, coverage weight). **Only C0 and C4 were run on real tasks**, so no component is isolated.

#### P3.2.5 TIE (the external comparison)
"Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models", arXiv:2606.16281 (citation from `SA-CTCA/08`).

Confirmed from the local reimplementation in commit `25df7ff` (branch `ctca-correction-plan`, `dllm/pipelines/tie/sampler.py`, `relay.py`):

- Both models decode **separately**. Every 16 steps the one whose predicted answer tokens changed least (tie-break: higher confidence) becomes leader, and its partial text is copied to the other.
- 16 slots are reserved for the answer after a fixed `\nAnswer:` marker, and they are filled last.
- **It selects trajectories. It does not average probabilities.** This is the main contrast with TSE.
- Its relay maps every end marker to the receiver's own EOS (docstring: "End markers are relayed as native EOS tokens"). CTCA projection does not (section P3.5).
- The code that produced W&B runs 470435 and 476719 was not found locally. I assume, but did not verify, that it matches `25df7ff`.

---

### P3.3 Commits, in order

| Commit | Date | What changed | Why / consequence |
|---|---|---|---|
| `78f16d4` | 24 Nov 18:35 | CTCA projection rewrite (three routes, cache v42), greedy GSM8K launcher, single-model mode; 35 files, +1842/−1406 | Makes single models and CTCA run through one harness |
| `dd960c0` | 2 Dec | Load RL dependencies on demand | Fixes `No module named 'trl'`, which killed 433461/433462/433471/433472 ([V], .err) |
| `31a0798` | 2 Dec | Union sampler, 556 lines + tests | Tests whether removing the "master" helps |
| `8b0b9f4` | 2 Dec | HumanEval, MATH500, MBPP launchers | Moves beyond GSM8K |
| `3d37bf5` | 2 Dec | Distribution tracing + HTML viewer | Per-token diagnosis; source of the evidence in section P3.5 |
| `3660967` | 2 Dec | AGENTS.md | — |
| `6b08379` | 8 Dec 15:27 | MATH500 final-answer extraction | Repairs grading. It also strips a trailing `Iterate`, i.e. it hides a symptom of section P3.5 |
| `26090b0` | 8 Dec 15:27 | `begin_suppress_tokens` for single models and CTCA; MBPP batch 1 | Enables the control that overturns the HumanEval claim |
| `a9272bf` | 8 Dec 15:27 | Union launchers | — |
| `ecc9627` | 8 Dec 15:28 | The two .tex reports | Written **before** the control finished (466207 ended 8 Dec 20:55) |
| `7cdd2fe` | 8 Dec 15:28 | AGENTS.md (`sacct`) | — |
| `b986c2a` | 18 Dec 12:26 | Report update, 0-shot 256-step configs | Still carries the +9.15 claim, 10 days after the control |

At temperature 0, the scoring functions I compared use the same rule for single models and CTCA (maximum probability), at `78f16d4` and at `26090b0` without suppression. `git diff 78f16d4 3660967` shows no change to `scoring.py`, `sampler.py`, `fusion.py`, `selection.py` or `projection.py`, so baselines and CTCA runs used the same scoring code. Result files record the commit but not whether the tree had uncommitted edits.

---

### P3.4 Experiments

#### P3.4.1 JS-gated pilots (24 Nov, tail of Phase 2)
32 or 64 GSM8K **training** questions, 0-shot, 256/128/16, batch 1.

| Job | Variant | Score |
|---|---|---|
| 432695 | periodic JS ensemble | 25/32 = 78.1% |
| 432899 | selective JS, LLaDA owner | 52/64 = 81.25% |
| 432963 | selective JS, Dream owner | 47/64 = 73.4% |

Tiny n, training questions. Context only.

#### P3.4.2 First 300 GSM8K questions (24–25 Nov)
**Objective:** first like-for-like test of the rewritten projection. 5-shot, 256/64/16, batch 16.

| Job | Arm | Score |
|---|---|---|
| 433481 | LLaDA | 201/300 = 67.0% |
| 433482 | Dream | 193/300 = 64.3% |
| 433483 | CTCA, Dream-led | **206/300 = 68.7%** |
| 433484 | CTCA, LLaDA-led | 190/300 = 63.3% |

Dream-led CTCA looked best by 5 questions. **It did not hold on the full set (section P3.4.4).** This is a good example of why the small pilot was not enough.

#### P3.4.3 Why do they disagree? doc-23 replay and traces (25–26 Nov)
- **doc-23 replay**, first 32 questions: Dream 16, LLaDA 14, Dream-led 18 (434846, repeated with tracing by 434947), LLaDA-led 16.
- **Disagreement traces** (437560): 11 questions chosen *because* the arms disagreed. Dream-led 8/11, LLaDA-led 7/11. These are selected cases, not an accuracy estimate.
- Each trace records, for every committed token, both probabilities and the projection route. An HTML viewer sits next to each (`ctca-disagreement-traces/437560/*/doc-*/trace.html`).
- I used these traces for section P3.5. I found no project document that reports the end-token finding.

#### P3.4.4 Full GSM8K, 5-shot, 64 steps (26–30 Nov)
**Objective:** confirm the pilot on all 1,319 questions. 256/64/16, batch 16. Same prompt per model (hashes match).

| Job | Arm | Correct | % | Eval s |
|---|---|---|---|---|
| 437570 | LLaDA | **893** | **67.70** | 9,409 |
| 437571 | Dream | 827 | 62.70 | 5,181 |
| 446636 | CTCA, Dream-led | 872 | 66.11 | 19,331 |
| 446637 | CTCA, LLaDA-led | 833 | 63.15 | 20,340 |

| Comparison | Fixes | Breaks | Net | p |
|---|---|---|---|---|
| Dream-led vs LLaDA | 189 | 210 | −21 (−1.59 pp) | 0.32 |
| Dream-led vs Dream | 231 | 186 | **+45 (+3.41 pp)** | 0.031 |
| LLaDA-led vs LLaDA | 188 | 248 | **−60 (−4.55 pp)** | 0.0047 |
| LLaDA-led vs Dream | 230 | 224 | +6 | 0.81 |

**Reading.** Dream-led fusion lifts Dream, the weaker model here, but does not reach LLaDA. LLaDA-led fusion significantly hurts LLaDA. Either LLaDA or Dream is right on 1,076/1,319 (81.6%), so the models are complementary. Averaging does not capture that: it breaks about as many answers as it fixes.

#### P3.4.5 HumanEval (30 Nov – 10 Dec) — the central correction
**Objective:** does fusion help on code? 0-shot, 768 tokens, 164 problems, batch 4.

| Job | Arm | Steps/block | Suppression | Correct | % | Answers <50 chars |
|---|---|---|---|---|---|---|
| 447595 | LLaDA | 192/32 | no | 32 | 19.51 | 0 |
| 447596 | Dream | 192/32 | no | 43 | 26.22 | 9 |
| 448908 | LLaDA | 384/768 | **no** | 30 | 18.29 | **108** |
| 448915 | Dream | 384/768 | no | 44 | 26.83 | 52 |
| 451585 | CTCA, LLaDA-led | 384/768 | no | 59 | 35.98 | 44 |
| 451680 | CTCA, Dream-led | 384/768 | no | 52 | 31.71 | 38 |
| **466207** | **LLaDA** | 384/768 | **yes** | **56** | **34.15** | 1 |
| **470124** | **CTCA, LLaDA-led** | 384/768 | **yes** | **55** | **33.54** | 24 |

*Suppression* = the confidence of LLaDA's end tokens (126081, 126348) is set to 0 when ranking slots, so "end" is not committed early. The predicted token itself is unchanged (`scoring.py`, `26090b0`).

**All paired comparisons among the four LLaDA-side runs, plus Dream:**

| From → to | Fixes | Breaks | Net | p |
|---|---|---|---|---|
| LLaDA → LLaDA+sup | 31 | 5 | +26 (+15.85 pp) | 1.3e-5 |
| LLaDA → CTCA | 32 | 3 | +29 (+17.68 pp) | 4.2e-7 |
| LLaDA → CTCA+sup | 28 | 3 | +25 (+15.24 pp) | 4.6e-6 |
| **LLaDA+sup → CTCA+sup (matched)** | 13 | 14 | **−1 (−0.61 pp, CI −6.8..+5.6)** | **1.00** |
| LLaDA+sup → CTCA | 18 | 15 | +3 (+1.83 pp) | 0.73 |
| CTCA → CTCA+sup | 12 | 16 | −4 (−2.44 pp) | 0.57 |
| Dream → CTCA (the report's +9.15) | 24 | 9 | +15 (+9.15 pp) | 0.014 |
| Dream → CTCA+sup | 21 | 10 | +11 (+6.71 pp) | 0.071 |
| Dream → LLaDA+sup | 24 | 12 | +12 (+7.32 pp) | 0.065 |
| Dream → CTCA, Dream-led | 18 | 10 | +8 (+4.88 pp) | 0.18 |

**What happened.**
- Unsuppressed LLaDA stops almost at once: 108 of 164 answers are under 50 characters. Example, problem 0: a one-line `return any(...)`, wrong. With suppression it writes the correct double loop.
- One switch, with no second model, recovers essentially the whole CTCA gain. On those 108 problems: LLaDA 16, LLaDA+sup 33, CTCA 34, CTCA+sup 31.
- **Likely mechanism ([I], strongly supported by section P3.5):** Dream never supports LLaDA's end token after projection, so fusion halves LLaDA's end-token confidence (0.998 → 0.499). CTCA was acting as accidental EOS suppression.

**Consequence for the abstract.** "+9.15 points on the strongest standalone" compares CTCA to Dream's 26.83%, because LLaDA was running with a known defect. Once fixed, the strongest standalone is LLaDA at 34.15%, and the difference is +1.83 (unmatched) or −0.61 (matched). **The claim should be withdrawn.**

**What the control does not settle.** The suppressed CTCA run suffers most visibly from the leak in section P3.5: 70/164 outputs contain `。`. A CTCA run with end tokens mapped correctly has never been done.

#### P3.4.6 MATH500 (30 Nov – 8 Dec)
0-shot, 512/256/512, batch 4, n=500. The prompt asks for reasoning, then a final answer.

| Job | Arm | Original | Corrected EM | Math-Verify | Median answer length |
|---|---|---|---|---|---|
| 448925 | LLaDA | 77 | 80 (16.0%) | 99 (19.8%) | 1,227 chars |
| 448829 | Dream | 96 | 104 (20.8%) | 114 (22.8%) | **2 chars** |
| 452344 | CTCA, LLaDA-led | 120 | **125 (25.0%)** | **162 (32.4%)** | 1,167 |
| 451490 | CTCA, Dream-led | 73 | 94 (18.8%) | 126 (25.2%) | 227 |

All twelve counts match the reports and `math500_rescored_448925_448829_452344_451490.jsonl` [V].
Earlier 512/128/32 baselines: LLaDA 80 (447597), Dream 55 (447592), original grader.

| Comparison | Corrected EM | Math-Verify |
|---|---|---|
| LLaDA-led vs LLaDA | +77/−32, +9.0 pp, p=1.9e-5 | +93/−30, **+12.6 pp, p=1.1e-8** |
| LLaDA-led vs Dream | +80/−59, +4.2 pp, **p=0.089** | +87/−39, +9.6 pp, p=2.3e-5 |
| Dream-led vs Dream | +57/−67, −2.0 pp, p=0.42 | +69/−57, +2.4 pp, p=0.33 |

**What is solid.** LLaDA-led CTCA beats LLaDA alone under every grader. Unlike HumanEval, this is not explained by near-empty answers: 494/500 LLaDA answers exceed 50 characters. **This is the strongest positive result in Phase 3.**

**What is not.**
- Dream alone gave a bare answer (under 50 characters) on 455/500 questions, 18 of them empty, despite being asked to show reasoning. "+4.2 / +9.6 over the strongest standalone" compares against a model that was not reasoning. (Making Dream write more is not guaranteed to help: with 32-token blocks and half the steps it wrote long answers and scored 11.0%.)
- The +4.2 corrected-EM gain is not significant at 5%.
- LLaDA still shows some early stopping: 65 answers under 300 characters vs 31 for CTCA. No suppressed control exists.
- All absolute scores are low. The TIE paper's MATH-500 figures, as quoted in the project notes, are 37.4 (LLaDA-1.5, a different checkpoint) and 48.0 (Dream).

**Grader note.** The legacy grader compared the whole ending text. The new extractor changed Dream-led most (+21), and 10 of those 21 contain ` Iterate`, the junk token from section P3.5.

#### P3.4.7 MBPP (30 Nov – 10 Dec) — absent from both .tex reports
3-shot, 512/256/512, n=500. The matched set uses batch 1.

| Job | Arm | Batch | Correct | % | Eval s |
|---|---|---|---|---|---|
| **465971** | **Dream** | 1 | **229** | **45.8** | 13,466 |
| 465970 | LLaDA | 1 | 137 | 27.4 | 15,859 |
| 470123 | CTCA, Dream-led | 1 | 187 | 37.4 | 51,914 |
| 465972 | CTCA, LLaDA-led | 1 | 141 | 28.2 | 55,160 |
| 448830 | Dream | 4 | 230 | 46.0 | — |
| 448831 | LLaDA | 2 | 141 | 28.2 | — |
| 458913 | CTCA, LLaDA-led | 2 | 136 | 27.2 | — |
| 447593 | Dream (1024/256/32) | 4 | 153 | 30.6 | — |

| Comparison (batch 1) | Fixes | Breaks | Net | p |
|---|---|---|---|---|
| Dream-led vs Dream | 39 | 81 | **−42 (−8.4 pp)** | 0.00016 |
| Dream-led vs LLaDA | 86 | 36 | +50 (+10.0 pp) | 6.9e-6 |
| LLaDA-led vs LLaDA | 72 | 68 | +4 (+0.8 pp) | 0.80 |
| LLaDA-led vs Dream | 33 | 121 | **−88 (−17.6 pp)** | 5e-13 |

**Reading.** Mixing in a much weaker model pulls the stronger one down. Fixed α=0.5 cannot say "trust Dream here". LLaDA had no suppression in these runs (124/500 answers under 50 characters), so its 27.4% may be understated. That does not affect the loss against Dream.
**This result must be in the thesis.** All four arms finished by 10 Dec, before the 18 Dec report update, which lists GSM8K, HumanEval and MATH500 only.

#### P3.4.8 Union sampler (2–7 Dec)
**Objective ([I], from the code):** remove the asymmetry of having a master, and commit only text both models can represent.

| Job | "Master" | GSM8K 5-shot | Eval s |
|---|---|---|---|
| 460780 | LLaDA | 816 = 61.87% | 31,881 |
| 458911 | Dream | 816 = 61.87% | 31,815 |

- For all 1,319 questions the two runs match on score, answer length and extracted answer [V]. The method is symmetric at α=0.5, so the report's two union rows are **one experiment run twice**, not two confirmations.
- vs LLaDA: +176/−253, −5.84 pp, p=0.0002. vs Dream-led projection: −4.25 pp, p=0.0019.
- HumanEval union hit the time limit after 4 and 5 of 41 batches, at 3 to 4 hours per batch (458912_0/_1). Too slow for a 768-slot block.
- **Conclusion:** worse and slower than projection. Dropped.

#### P3.4.9 GSM8K 0-shot, 256 steps (11–15 Dec) — the cleanest GSM8K test
**Objective [I]:** the reports suspected the 64-step schedule was hiding CTCA's gains. So spend one step per token.
256 tokens, 256 steps, batch 1, top-k 32, α=0.5, n=1,319, flexible-extract.

| Run | Arm | Block | Correct | % |
|---|---|---|---|---|
| g96obahi (repeated: ulx8ujhx) | **Dream alone** [W] | 16 | 1,089 | **82.56** |
| cfaec236d61878de (job 470435) | TIE [W] | 16 | 1,043 | 79.08 |
| 2b9b3fe51d810bdb (job 476719) | TIE [W] | 16 | 1,042 | 78.99 |
| c7jdn52s | LLaDA alone [W] | 16 | 1,032 | 78.24 |
| zmrsmwo9 | LLaDA + suppression [W] | 16 | 1,031 | 78.17 |
| 486451 | CTCA, LLaDA-led | 16 | 1,009 | 76.50 |
| 486188 | CTCA, Dream-led | 16 | 997 | 75.59 |
| 478005 | CTCA, Dream-led | 256 | 868 | 65.81 |
| 478291 | CTCA, LLaDA-led | 256 | 860 | 65.20 |

The W counts are score × 1,319. Those runs have no per-question files here, so comparisons with them are **unpaired** (two-proportion z):

| Comparison | Difference | 95% CI | z |
|---|---|---|---|
| CTCA LLaDA-led vs Dream | −6.07 pp | −9.14..−2.99 | −3.87 |
| CTCA Dream-led vs Dream | −6.97 pp | −10.07..−3.88 | −4.42 |
| CTCA LLaDA-led vs LLaDA | −1.74 pp | −4.94..+1.45 | −1.07 (n.s.) |
| CTCA Dream-led vs LLaDA | −2.65 pp | −5.87..+0.56 | −1.62 (n.s.) |
| TIE (470435) vs Dream | −3.49 pp | −6.49..−0.49 | −2.28 |
| TIE (470435) vs CTCA LLaDA-led | +2.58 pp | −0.59..+5.75 | 1.59 (n.s.) |

**Precise wording:** both CTCA scores are below both members. The gap to Dream is significant. The gap to LLaDA is not.

**Schedule effect (paired, [V]):** block 256 → 16 gives LLaDA-led +251/−102 (+11.30 pp, p≈1e-15) and Dream-led +250/−121 (+9.78 pp, p≈2e-11). With one big block, 175 LLaDA-led and 133 Dream-led answers were under 50 characters. With 16-token blocks, 1 and 0.

**The harness is sound at this setting:** Dream alone at 82.56% is close to the upstream 82.0% quoted in the report (256/256, 0-shot, batch 1).

**Settings compared with the baselines:**

| Setting | CTCA 486188/486451 | Dream g96obahi | LLaDA c7jdn52s | Matters? |
|---|---|---|---|---|
| tokens/steps/block, batch, shots, dtype, temperature | 256/256/16, 1, 0, BF16, 0 | same | same | Matched |
| Task and metric | gsm8k_cot, flexible-extract | same | same | Matched |
| Batch size | 1 | 1 | 1 | **Matched; not a confound here** |
| Harness | `tse_llada` | `tse_llada` | `llada` | Probably not: Dream scores 82.56 in both (ulx8ujhx used `llada`) |
| Excluded tokens | mask + unassigned IDs | same code path | mask only | Unlikely |
| Projection top-k | 32 (64 in all other CTCA runs) | — | — | Not tested |
| Chat template | on ([V], saved prompts) | **not recorded in W&B** | **not recorded** | Cannot confirm |
| Model passes per question | 256 per model, **512 total** | 256 | 256 | CTCA gets twice the compute and still loses |

**TIE caveats.** Its prompt differs ("Solve the following math problem step by step… Answer:") and it reserves 16 answer slots. It uses 333,707 passes per model, i.e. 253 per question per model, about the same as CTCA. Its own scorer gives 74.15% and 72.48%. The 79% figures are a rescoring with flexible-extract (documented in the W&B config for 470435).

#### P3.4.10 SA-CTCA (18–19 Dec)
GSM8K 5-shot, 256/64/16, **batch 1**.

| Set | LLaDA alone | Dream alone | C0 LLaDA-led | C0 Dream-led | C4 LLaDA-led | C4 Dream-led |
|---|---|---|---|---|---|---|
| 16 questions (501190) | — | — | 7 | 8 | 8 | 9 |
| 128 questions (502057/502062) | **94** | 82 | 81 | 83 | 84 | crashed after 52 |

- C4 vs C0 (LLaDA-led): +22/−19, +2.34 pp, p=0.755. **No detectable difference.**
- C4 vs LLaDA alone: +7/−17, −7.81 pp, p=0.064.
- C4 changes fewer of LLaDA's answers than C0 does (24 vs 47 flips). Plausible, since unmatched slots stay master-only.
- Eval time [D]: C4 56.9 min, C0 19.1, LLaDA 10.5. Micro-benchmark [D]: C4 is 12.6–17.1× slower per round at 256–768 slots, with 87–89% of that in candidate search.
- The Dream-led crash is `Committed run failed lossless auxiliary reconstruction`. Document 587 is suspected, not confirmed [D].
- None of the 128 C4 outputs contains `。`, against 8/128 for C0. C4 does not use the anchor fallback, so it avoids section P3.5.
- **Status:** implemented, unproven, expensive. 128 questions cannot detect a difference of a few points.

#### P3.4.11 `stable3` and `entropy_75_uniform70_80` (24–27 Dec)
Uncommitted code, LLaDA-led, projection.

- **stable3:** besides the schedule, also commit any slot whose fused top token was unchanged for 3 steps running. Goal: finish early.
- **entropy gate:** fuse 50/50 only on the ~70–80% of open slots where the master is *least* certain. Elsewhere use the master alone. Goal: stop the auxiliary disturbing confident slots.

| Job | Task | Variant | Score | vs C0 LLaDA-led | Steps | Generation s |
|---|---|---|---|---|---|---|
| 521931 | GSM8K | stable3 | 754 = **57.16%** | +109/−188, **−5.99 pp**, p=5e-6 | 63.87 of 64 | 14,158 |
| 516637 | GSM8K | entropy | 815 = 61.79% | +199/−217, −1.36 pp, p=0.40 | 64 | 14,302 |
| 523324 | GSM8K | entropy, repeat | 815, all 1,319 match | — | 64 | 14,317 |
| 514131 | HumanEval | stable3 | 12 = **7.32%** | +1/−48, **−28.7 pp**, p=2e-13 | **10.6 of 384** | 1,178 |
| 521882 | HumanEval | entropy | **no score** (time limit at 128/164) | — | 384 | — |

(M: `metrics.json`, `batches.jsonl`, samples.)

**Accuracy against compute:**
- **stable3 on GSM8K saves nothing.** It makes 54,196 extra commits (16% of slots), but a batch of 16 can only stop when every example in it is done. Total steps: 5,301 vs 5,312.
- **stable3 on HumanEval is fast and broken.** It uses 97% fewer steps, because 97.6% of slots are committed by the stability rule. The outputs are mostly filler: 151/164 contain `。`. In a 768-slot block, far-away slots predict the same filler for 3 steps because they have no context yet. **Stable does not mean correct.**
- **The entropy gate saves no passes.** Both models still run at every step.
- **Do not claim a speed-up from wall time.** Both new GSM8K runs took about 15,300 s against 20,340 s for C0 446637. The entropy run does the same 64 steps, so the difference comes from code or node, not from either method.
- **The entropy gate is nearly inert in a single large block.** Only 517 of 98,304 HumanEval commits (0.53%) were fused, against 40.99% on GSM8K. Commits go to the most confident slots, and the gate fuses only the least confident ones. HumanEval entropy was therefore almost LLaDA alone.

---

### P3.5 The end-token leak (new, from traces and cached tables)

**Defect.** `_decoded_vocabulary` skips special tokens, so EOS/EOT never get an exact match. They stay in `unmatched_ids` and go through the *relative-anchor* fallback, which spreads them over ordinary words.

**Direct evidence [V], cached projection tables:**

| Auxiliary token | Best master token | Weight |
|---|---|---|
| LLaDA `<\|eot_id\|>` | Dream `" Iterate"` | 0.90 |
| Dream `<\|endoftext\|>` | LLaDA `"。\"` | 0.68 |
| Dream `<\|im_end\|>` | LLaDA raw byte token | 0.91 |

Row lookup assumes the added tokens are the last rows of each table. The two junk strings match exactly what appears in the outputs, which supports that.

**Trace evidence [V], 11 questions each way:**
- Dream-led: 903 of 2,816 commits are `<|endoftext|>`, with mean master probability 0.999, projected auxiliary probability 0.000 and fused 0.500.
- LLaDA-led: 845 `<|endoftext|>` commits, 0.998 / 0.000 / 0.499.
- So the two models can agree the answer is finished, and the fusion records it as a disagreement.

**How often junk reaches the output [V], and accuracy with and without it:**

| Run | Junk | Outputs with it | Accuracy with | Accuracy without |
|---|---|---|---|---|
| 486188 GSM8K 0-shot, Dream-led | Iterate | 402/1,319 | 70.6% | 77.8% |
| 478005 GSM8K block 256, Dream-led | Iterate | 340/1,319 | 54.1% | 69.9% |
| 446636 GSM8K 5-shot, Dream-led | Iterate | 137/1,319 | 38.7% | 69.3% |
| 446637 GSM8K 5-shot, LLaDA-led | 。 | 77/1,319 | 45.5% | 64.3% |
| 451490 MATH500, Dream-led (original grader) | Iterate | 179/500 | 7.8% | 18.4% |
| 452344 MATH500, LLaDA-led (original grader) | 。 | 89/500 | 22.5% | 24.3% |
| 451585 HumanEval, LLaDA-led | 。 | 28/164 | 35.7% | 36.0% |
| 470124 HumanEval, LLaDA-led + sup | 。 | 70/164 | 38.6% | 29.8% |

None of the single-model runs I scanned contains `。`. A few contain `Iterate` legitimately (LLaDA, in code answers).

**Caution.** The accuracy gaps are associations. Harder questions may simply leak more, and 470124 goes the other way. Fixing the leak may or may not raise accuracy. On GSM8K a trailing word often does not change the extracted number.

**Fix (small):** map end tokens to end tokens before the fallback, as TIE's relay and the union sampler already do. Then rerun 486188, 486451 and 470124.

---

### P3.6 Master table: every completed evaluation

Score = correct/n. "date" = completion. Passes per question = steps × (1 for a single model, 2 for CTCA). W&B ids in parentheses are progress runs.

| Date | Job | Task | Shots | n | tok/steps/block | bs | Variant | Score | % | W&B |
|---|---|---|---|---|---|---|---|---|---|---|
| 11-24 | 432695 | GSM8K train | 0 | 32 | 256/128/16 | 1 | periodic JS | 25 | 78.1 | not found |
| 11-24 | 432899 | GSM8K train | 0 | 64 | 256/128/16 | 1 | selective JS, LLaDA owner | 52 | 81.25 | not found |
| 11-24 | 432963 | GSM8K train | 0 | 64 | 256/128/16 | 1 | selective JS, Dream owner | 47 | 73.4 | not found |
| 11-24 | 433482 | GSM8K first 300 | 5 | 300 | 256/64/16 | 16 | Dream | 193 | 64.33 | 8e7y4yo2 |
| 11-24 | 433481 | GSM8K first 300 | 5 | 300 | 256/64/16 | 16 | LLaDA | 201 | 67.00 | tf962mmh |
| 11-24 | 433483 | GSM8K first 300 | 5 | 300 | 256/64/16 | 16 | proj Dream-led k64 | 206 | 68.67 | unk7bnop (m5qewl3k) |
| 11-25 | 433484 | GSM8K first 300 | 5 | 300 | 256/64/16 | 16 | proj LLaDA-led k64 | 190 | 63.33 | hm1zogyo (l71m11rh) |
| 11-25 | 434798 | GSM8K first 32 | 5 | 32 | 256/64/16 | 16 | Dream | 16 | 50.0 | — |
| 11-25 | 434800 | GSM8K first 32 | 5 | 32 | 256/64/16 | 16 | LLaDA | 14 | 43.8 | — |
| 11-25 | 434846, 434947 | GSM8K first 32 | 5 | 32 | 256/64/16 | 16 | proj Dream-led | 18 | 56.3 | — |
| 11-25 | 434799 | GSM8K first 32 | 5 | 32 | 256/64/16 | 16 | proj LLaDA-led | 16 | 50.0 | — |
| 11-26 | 437560_0/_1 | GSM8K, 11 chosen | 5 | 11 | 256/64/16 | 1 | proj Dream-led / LLaDA-led | 8 / 7 | selected cases | — |
| 11-26 | 437571 | GSM8K | 5 | 1319 | 256/64/16 | 16 | Dream | 827 | 62.70 | 5swxm5cl |
| 11-26 | 437570 | GSM8K | 5 | 1319 | 256/64/16 | 16 | LLaDA | 893 | 67.70 | n619xs6t |
| 11-30 | 446509 / 446532 | HumanEval | 0 | 8 | 768/192/32 | 4 | LLaDA / Dream | 3 / 4 | pilot | efljpuur / 5pbygdmj |
| 11-30 | 447228 / 447318 | HumanEval | 0 | 8 | 768/192/32 | 4 | proj LLaDA-led / Dream-led | 2 / 3 | pilot | yfch0lm1 (njryfrkj) / a5e62bdg (gfyd6m9h) |
| 11-30 | 446547 / 446610 | MBPP | 3 | 8 | 1024/256/32 | 4 | LLaDA / Dream | 2 / 2 | pilot | jdwvwqzr / mgvalsad |
| 11-30 | 446638 / 447332 | MBPP | 3 | 8 | 1024/256/32 | 4 | proj Dream-led / LLaDA-led | 0 / 0 | pilot | 37tztg43 (yo7wflw0) / 1ytuhgrf (w1mvufhw) |
| 11-30 | 446564 / 446609 | MATH500 | 0 | 8 | 512/128/32 | 4 | LLaDA / Dream | 0 / 2 | pilot | ana9t8ro / d27ty299 |
| 11-30 | 446720 / 446553 | MATH500 | 0 | 8 | 512/128/32 | 4 | proj LLaDA-led / Dream-led | 2 / 2 | pilot | k4cpps7q (gypyoorn) / v427qocq (czhks67x) |
| 11-30 | 446636 | GSM8K | 5 | 1319 | 256/64/16 | 16 | proj Dream-led k64 | 872 | 66.11 | 7dep9vvu (147ymr4y) |
| 11-30 | 446637 | GSM8K | 5 | 1319 | 256/64/16 | 16 | proj LLaDA-led k64 | 833 | 63.15 | i90sg8rv (mz3wttp5) |
| 11-30 | 447596 | HumanEval | 0 | 164 | 768/192/32 | 4 | Dream | 43 | 26.22 | btfzegu3 |
| 11-30 | 447595 | HumanEval | 0 | 164 | 768/192/32 | 4 | LLaDA | 32 | 19.51 | 7jlnm7xo |
| 11-30 | 447592 | MATH500 | 0 | 500 | 512/128/32 | 4 | Dream (orig grader) | 55 | 11.0 | 08cha9gm |
| 11-30 | 447597 | MATH500 | 0 | 500 | 512/128/32 | 4 | LLaDA (orig grader) | 80 | 16.0 | x8y66zoz |
| 12-01 | 447593 | MBPP | 3 | 500 | 1024/256/32 | 4 | Dream | 153 | 30.6 | 7lxwk69z |
| 12-01 | 448915 | HumanEval | 0 | 164 | 768/384/768 | 4 | Dream | 44 | 26.83 | br3zpr6c |
| 12-01 | 448908 | HumanEval | 0 | 164 | 768/384/768 | 4 | LLaDA | 30 | 18.29 | ee3xh91h |
| 12-01 | 448829 | MATH500 | 0 | 500 | 512/256/512 | 4 | Dream | 96 / 104 / 114 | 19.2 / 20.8 / 22.8 | 4g46xp01 |
| 12-01 | 448925 | MATH500 | 0 | 500 | 512/256/512 | 4 | LLaDA | 77 / 80 / 99 | 15.4 / 16.0 / 19.8 | qoz0m3oi |
| 12-01 | 448830 | MBPP | 3 | 500 | 512/256/512 | 4 | Dream | 230 | 46.0 | aipdikbe |
| 12-02 | 448831 | MBPP | 3 | 500 | 512/256/512 | 2 | LLaDA | 141 | 28.2 | iby1crwy |
| 12-03 | 451585 | HumanEval | 0 | 164 | 768/384/768 | 4 | proj LLaDA-led | 59 | 35.98 | rw3soah6 (s2attetg) |
| 12-03 | 451680 | HumanEval | 0 | 164 | 768/384/768 | 4 | proj Dream-led | 52 | 31.71 | g0flet2j (rsjg9jy9) |
| 12-03 | 452344 | MATH500 | 0 | 500 | 512/256/512 | 4 | proj LLaDA-led | 120 / 125 / 162 | 24.0 / 25.0 / 32.4 | 27qy3mgx (3rt8bm7w) |
| 12-03 | 451490 | MATH500 | 0 | 500 | 512/256/512 | 4 | proj Dream-led | 73 / 94 / 126 | 14.6 / 18.8 / 25.2 | uif7d42f (rqxb915j) |
| 12-06 | 460780, 458911 | GSM8K | 5 | 1319 | 256/64/16 | 16 | union (matching outputs) | 816 | 61.87 | 5cr6oqa0 (y8u1u6ap), 00hb2aff (b2gzukcp) |
| 12-07 | 458913 | MBPP | 3 | 500 | 512/256/512 | 2 | proj LLaDA-led | 136 | 27.2 | t0yad7aw (9m1demnd) |
| 12-08 | 466207 | HumanEval | 0 | 164 | 768/384/768 | 4 | LLaDA + suppression | 56 | 34.15 | bcdki4a3 |
| 12-08 | 465971 | MBPP | 3 | 500 | 512/256/512 | 1 | Dream | 229 | 45.8 | q0je7jxq |
| 12-08 | 465970 | MBPP | 3 | 500 | 512/256/512 | 1 | LLaDA | 137 | 27.4 | fvctxo6x |
| 12-09 | 465972 | MBPP | 3 | 500 | 512/256/512 | 1 | proj LLaDA-led | 141 | 28.2 | y11x2kkp (s6l3p93g) |
| 12-09 | 470435 | GSM8K | 0 | 1319 | 256/≈253/16 | — | TIE [W] | 1043 | 79.08 | cfaec236d61878de |
| 12-10 | 470124 | HumanEval | 0 | 164 | 768/384/768 | 4 | proj LLaDA-led + suppression | 55 | 33.54 | m79q7356 (zhfud4n3) |
| 12-10 | 470123 | MBPP | 3 | 500 | 512/256/512 | 1 | proj Dream-led | 187 | 37.4 | 992qfxej (f0iav7ti) |
| 12-10 | — | GSM8K | 0 | 1319 | 256/256/16 | 1 | LLaDA [W] | 1032 | 78.24 | c7jdn52s |
| 12-10 | — | GSM8K | 0 | 1319 | 256/256/16 | 1 | LLaDA + suppression [W] | 1031 | 78.17 | zmrsmwo9 |
| 12-10 | — | GSM8K | 0 | 1319 | 256/256/16 | 1 | Dream [W] | 1089 | 82.56 | g96obahi |
| 12-11 | — | GSM8K | 0 | 1319 | 256/256/16 | 1 | Dream, other harness [W] | 1089 | 82.56 | ulx8ujhx |
| 12-11 | 476719 | GSM8K | 0 | 1319 | 256/≈253/16 | — | TIE [W] | 1042 | 78.99 | 2b9b3fe51d810bdb |
| 12-12 | 478005 | GSM8K | 0 | 1319 | 256/256/256 | 1 | proj Dream-led k32 | 868 | 65.81 | r8tsx0nu (jw68608v) |
| 12-13 | 478291 | GSM8K | 0 | 1319 | 256/256/256 | 1 | proj LLaDA-led k32 | 860 | 65.20 | 0zvqaljo (jq9y4y01) |
| 12-15 | 486451 | GSM8K | 0 | 1319 | 256/256/16 | 1 | proj LLaDA-led k32 | 1009 | 76.50 | 13285ox6 (3swc98kx) |
| 12-15 | 486188 | GSM8K | 0 | 1319 | 256/256/16 | 1 | proj Dream-led k32 | 997 | 75.59 | mg0n7pa2 (dz876xao) |
| 12-18 | 501676 / 501681 | GSM8K ids 0–15 | 5 | 16 | 256/64/16 | 1 | C0 LLaDA-led / Dream-led | 7 / 8 | pilot | off |
| 12-18 | 501689 / 501190 | GSM8K ids 0–15 | 5 | 16 | 256/64/16 | 1 | C4 LLaDA-led / Dream-led | 8 / 9 | pilot | off |
| 12-19 | 502057 | GSM8K, 128 sampled | 5 | 128 | 256/64/16 | 1 | LLaDA / Dream | 94 / 82 | 73.44 / 64.06 | off |
| 12-19 | 502062 | GSM8K, 128 sampled | 5 | 128 | 256/64/16 | 1 | C0 LLaDA-led / C0 Dream-led / C4 LLaDA-led | 81 / 83 / 84 | 63.28 / 64.84 / 65.63 | off |
| 12-25 | 514131 | HumanEval | 0 | 164 | 768/≈11 of 384/768 | 4 | proj LLaDA-led, stable3 | 12 | 7.32 | ojpucv8d (usamveaz) |
| 12-25 | 521931 | GSM8K | 5 | 1319 | 256/64/16 | 16 | proj LLaDA-led, stable3 | 754 | 57.16 | sh3ap7x0 (9v3zecul) |
| 12-25 | 516637 | GSM8K | 5 | 1319 | 256/64/16 | 16 | proj LLaDA-led, entropy | 815 | 61.79 | swl26vax (ul59vc0t) |
| 12-27 | 523324 | GSM8K | 5 | 1319 | 256/64/16 | 16 | proj LLaDA-led, entropy (repeat) | 815 | 61.79 | g5ibif1c (vi8zatag) |

MATH500 triples = original / corrected EM / Math-Verify. For the W rows the date is the W&B creation date. The n=300 counts are score × 300.
Also in the same W&B project but outside this worktree: `56581dfe4dc8ddeb` (10 Dec), a same-model, two-**prompt** fusion on LLaDA (54.89% fused vs 54.59% and 51.63%). It belongs to the `tse/study.py` work, not CTCA.

---

### P3.7 Failed or incomplete runs

| Jobs | Cause (from .err) |
|---|---|
| 433461, 433462, 433471, 433472 | `No module named 'trl'` → `dd960c0` |
| 435153_0/1, 435192–435195 | Task `gsm8k_cot_flexible_only.yaml` not found |
| 437561, 437562 | GPU busy or unavailable |
| 437563 | `srun` launch failure |
| 437564, 446508_3, 446508_5 | Log ends while loading checkpoints. Cause not recorded |
| 447594_2 (MBPP LLaDA) | **Out of GPU memory** → batch 2 → batch 1 |
| 451491_2, 451492_3 | Out of memory; another process held 17.5 GB on the same GPU |
| 454957_2, 454958_3, 454963_0/1, 454964_0/1 | Only one usable GPU visible (`device=1`, CUDA assert) |
| **458914_3** (MBPP Dream-led) | **Out of memory at 482/500** → rerun as 470123 |
| 458912_0/_1 (HumanEval union) | Time limit after 4 and 5 of 41 batches |
| 482708_0/1, 485921_0/1 | CUDA initialization failure → 486188 array succeeded |
| 502062 C4 Dream-led | Lossless-reconstruction error after 52 questions |
| 516637, first attempt (W&B 6x1ce45a) | Stopped at 1,248/1,319, then rerun. Cause not found |
| 521882 (HumanEval entropy, W&B bj8l5380) | Time limit at 128/164. No score saved |
| 515778, 515779, 523362 (27 Dec) | Empty `batches.jsonl`. Logs end at start-up without an error |

---

### P3.8 What worked

1. **The machinery.** Two models with different tokenizers share one denoising trajectory. The end-of-text handling (section P3.5) is the exception.
2. **Reproducibility.** The repeated entropy run matched on score, length and answer for all 1,319 questions. Dream alone reproduces the upstream score (82.56 vs 82.0) when settings match.
3. **MATH500, LLaDA-led vs LLaDA alone:** +12.6 pp by Math-Verify, p≈1e-8.
4. **Lifting the weaker model.** GSM8K 5-shot Dream-led vs Dream +3.4 pp (p=0.03). MBPP Dream-led vs LLaDA +10 pp.
5. **Diagnosis.** The project's own control exposed the HumanEval artefact, and its own traces expose the end-token leak.

### P3.9 What did not

1. Beating the best single model on GSM8K, in either setting, or on MBPP.
2. The HumanEval claim.
3. Union: slower and worse. 4. stable3: collapses. 5. Entropy gate: no gain, no savings.
6. SA-CTCA C4: no detectable gain over C0 at about 3× its cost.
7. **Efficiency.** CTCA costs about 2.1–3.9× the evaluation time of a single model (GSM8K 2.2×, HumanEval 3.0–3.7×, MATH500 3.4×, MBPP 3.5–3.9×), with two GPUs instead of one.

**Common thread [I].** Fixed 50/50 averaging treats the weaker model as equal everywhere. Fixes and breaks nearly cancel, and the result tends to land between the two models. The models *are* complementary: either one is right on 1,076/1,319 GSM8K 5-shot, 258/500 MBPP and 68/164 HumanEval (LLaDA suppressed). The open problem is choosing between them, not blending them.

### P3.10 How it led to the next phase
- GSM8K deficit → schedule hypothesis → 0-shot 256-step runs → schedule matters, but CTCA still trails Dream.
- "Slots may not line up" → SA-CTCA. "Stable tokens are safe" → stable3. "Do not disturb confident slots" → entropy gate.
- TIE's higher score with trajectory *selection*, plus the fixes/breaks pattern, fits the later move to referee, cross-check and conversion ideas (Phase 6; the link is my inference).

---

### P3.11 Suggested next steps (cheapest first)
1. Map end tokens to end tokens, add a unit test, rerun 486188, 486451 and 470124. **No accuracy gain is promised.**
2. Suppression controls for LLaDA on MATH500 and MBPP.
3. A Dream MATH500 baseline that actually reasons (e.g. 16-token blocks, 512 steps).
4. Save per-question outputs for the 0-shot baselines, so the CTCA comparison becomes paired.
5. Put MBPP, 466207/470124 and the 0-shot table into the report.

---

### P3.12 Check of the two .tex reports

| Claim | Verdict |
|---|---|
| All GSM8K, HumanEval, MATH500 table scores and correct counts | **Correct** (recomputed) |
| Dream-led fixed 189, broke 210 vs LLaDA | **Correct** |
| +9.15 HumanEval over strongest standalone | Arithmetic correct. **Conclusion invalid** after 466207/470124 |
| +4.2 MATH500 corrected EM | Arithmetic correct. **p=0.089.** Dream baseline not reasoning |
| +9.6 Math-Verify | Arithmetic correct, p=2e-5. Same Dream caveat |
| −1.59 GSM8K | Correct, p=0.32 |
| "Best CTCA configuration" | Chosen per benchmark on the test set: LLaDA-led for two, Dream-led for GSM8K |
| "Matched local decoding budgets" | Steps matched, model passes 2× |
| Two union rows | One experiment twice |
| MBPP | **Omitted**, and negative |
| 0-shot results (configs added in the same 18 Dec commit) | **Omitted**, and negative vs Dream |
| Upstream LLaDA uses begin suppression, local did not | Disclosed in `ctca_benchmark_report.tex`. The effect was not quantified |
| Schedule as an explanation for GSM8K | Partly tested since. Schedule matters a lot, but does not rescue CTCA |

### P3.13 Uncertainties and gaps
- **W&B-only baselines** (g96obahi, ulx8ujhx, c7jdn52s, zmrsmwo9, both TIE runs): no per-question data found, chat template not recorded. Project notes say the TIE files are in a home folder this account cannot read.
- **Batch size changes answers in BF16.** On the same 128 questions, batch 1 vs 16 gave: LLaDA 94 vs 92, Dream 82 vs 78, C0 LLaDA-led 81 vs 85, C0 Dream-led 83 vs 78. Only 26–44 of 128 outputs matched on score, length and answer. Differences of a few points between runs with different batch sizes mean little.
- One deterministic run per arm, one prompt per task, one model pair.
- Many comparisons were made. p-values near 0.03–0.05 should not be over-read.
- HumanEval has 164 problems, so the matched CI is about ±6 points. "No difference" there means "no difference large enough to see".
- The leak's effect on accuracy is unknown until it is fixed and rerun.
- SA-CTCA timing, precision and CPU-test claims come from project docs, not from my own runs.

---

## Phase 4. Remove the tokenizer problem and find the mechanism (8 to 17 December)

**Where.** `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements` (short name in this chapter: `W`) and `/home/juan.guevara/naruto/tse-gsm8k-window-sweep` (`SW`). `S` is `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study`.

### P4.1 Bottom line

1. **Question asked.** With the tokenizer problem removed (same vocabulary, same template), does averaging two diffusion LMs' probability distributions at every denoising step beat the better of the two models?
2. **Answer: not in any setting tested.** Fusion never significantly beats the best single member.

| Setting | Best single | Fusion | Fix / break vs best single | Exact McNemar p |
|---|---:|---:|---|---:|
| GSM8K, block 256, two prompts | A 720 | 724 | +82 / −78 | 0.813 |
| GSM8K, block 256, two checkpoints | A 720 | 736 | +84 / −68 | 0.224 |
| GSM8K, block 16, two checkpoints | B 933 | 931 | +120 / −122 | 0.949 |
| HumanEval (n=164) | B 43 | 45 | +12 / −10 | 0.832 |
| IFEval (n=541), strict prompt | B 247 | 226 | +26 / −47 | **0.019, fusion worse** |

3. **Why (best supported finding).** Fusion acts mainly through *where* the sampler commits, not *which token* it writes. Position-only fusion reproduces the full-fusion score and churn (722, +79/−77); token-only fusion changes 17 grades out of 1,319 (715, +6/−11).
4. **Fusion produces churn with a near-zero net effect.** At block 16 it recovers 44 questions both models miss and loses 70 that both models get right.
5. **Complementarity is real but not harvested.** At block 16 an oracle choosing between A and B would reach 1,071/1,319 (81.20%) against 70.74% for B.
6. **Disagreement (JSD) does not say when to fuse.** Fix-vs-break AUC is 0.590 for prompts and 0.446 for checkpoints.
7. **Decoding schedule matters about ten times more than fusion.** Block 256→16 adds 14 to 17 pp to every arm.
8. **What did improve accuracy is answer-level selection** (cascade 980/1,319 = 74.30%), but it was designed on the test set, and swapping its fusion call for another standalone run gives 976. It is not evidence for distribution fusion.

**Defensible thesis framing [I]:** a controlled study showing when and why naive trajectory-space averaging fails, with a mechanism (commit order), and a measured gap between the oracle and the averaged ensemble that motivates selective or decision-level collaboration.

---

### P4.2 Setup shared by all experiments

#### P4.2.1 Models

| Name | Identity |
|---|---|
| A | `GSAI-ML/LLaDA-8B-Instruct`, snapshot `08b83a6feb34df1a6011b80c3c00c7563e963b07` |
| B, checkpoint study | `GSAI-ML/LLaDA-1.5`, snapshot `84346fd91ba60252d260022201ad6fc5a3468fb2` |
| B, prompt study | the same LLaDA-8B-Instruct checkpoint with a different instruction |

- Prompt A: "Solve step by step." Prompt B: "Write the equations and check each calculation."
- In the checkpoint study both models use prompt A.
- Both pairs are LLaDA family. This phase never fuses more than two views, and never fuses across tokenizers.

#### P4.2.2 Fusion rule (`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/sampler.py`)

At each step, both views see the same partially filled continuation with their own prompt prefix:

- `p_A = softmax(logits_A / T_A)`, `p_B = softmax(logits_B / T_B)`, `p_F = α p_A + (1−α) p_B`, with α = 0.5 and T = 1.
- **Position rule:** rank still-masked positions by the maximum probability of `position_source` (a, b or fused); commit the top k.
- **Token rule:** write the argmax of `token_source` (a, b or fused).
- Commits are greedy and irrevocable. There is no sampling, so runs are deterministic.

Later variants:
- `fusion_window`: fuse only in a chosen part of decoding, A alone elsewhere.
- `disagreement_penalty` λ: priority = max p_F − λ·JSD(p_A, p_B), in nats.
- `log_prob=True`: geometric pooling, `softmax(½ log p_A + ½ log p_B)`.

#### P4.2.3 Decoding settings

| Task | New tokens | Steps | Commits/step | Block | Shots |
|---|---:|---:|---:|---|---|
| GSM8K "full canvas" | 256 | 64 | 4 | 256 | 5 |
| GSM8K "block 16" | 256 | 64 | 4 | 16 | 5 |
| HumanEval | 512 | 128 | 4 | 512 | 0 |
| IFEval | 1280 | 320 | 4 | 1280 | 0 |

bf16, batch 1, seed 0, harness revision `dca091dbee3d6ee1dab268e9f649aa64e8db97d8`.

#### P4.2.4 The absolute scores are low, and the committee will notice

The repo's own table (`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/examples/llada/README.md`, Table 2) for LLaDA-8B-Instruct:

| Benchmark | Official | Reproduced in dllm | This study, A alone |
|---|---:|---:|---:|
| GSM8K | 69.4 | 74.7 | 54.59 (block 256), 68.92 (block 16) |
| HumanEval | 49.4 | 47.0 | 24.39 |

Differences I can point to:
- **Commit rate.** The reproduced GSM8K and HumanEval runs use 512 tokens in 512 steps (one token per step). This study commits four per step.
- **End-token handling.** The reproduced GSM8K run sets `begin_suppress_tokens=[126081;126348]`. The TSE evaluator raises an error if `begin_suppress_tokens` is set (`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/eval.py`, lines 48–50), so no TSE run used it. HumanEval did suppress token 126081.
- **Canvas length.** 256 vs 512 tokens on GSM8K. HumanEval's canvas is the same 512.

Which of these causes the gap was not isolated. Two W&B runs from another phase (`runs_dllm-ensemble.jsonl`, rows 92 and 93) give LLaDA at block 16 with 256 steps, 0-shot: 78.17% with begin suppression and 78.24% without. At block 16, then, begin suppression made no visible difference. Those runs also differ from this study in shots and prompt.

**Implication:** every comparison here is internally matched and valid as a paired comparison, but it holds in a fast, low-accuracy decoding regime. Whether the conclusions carry over to one token per step is untested.

#### P4.2.5 Metrics

- **Flexible exact match** (last number in the response) is primary for GSM8K. **Strict** needs the phrase "The answer is X."
- **Fix:** baseline wrong, candidate right. **Break:** the reverse. p-values are exact two-sided McNemar.
- **Sensitivity [V, my calculation]:** with the observed flip rates, 80% power needs a true difference of about 2.6 pp (GSM8K block 256, checkpoints), 3.3 pp (GSM8K block 16), 4.4 pp (IFEval) and 8.0 pp (HumanEval). "No significant gain" therefore does not exclude a gain of 1 to 2 pp.

---

### P4.3 Commits and working-tree changes

| Commit | Date | Branch | What it does |
|---|---|---|---|
| `d16d959` | 12-11 14:16 | W | Adds `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/dllm/pipelines/tse/` (sampler, eval, study, trace, README), CPU tests, GSM8K launcher. The main runs had been executed on 12-10 from revision `ca17675` plus this then-uncommitted code. |
| `2589fd0` | 12-14 15:29 | SW | Two-checkpoint support, early/late windows, equal-budget sweep with 8-step windows. |
| `bd77442` | 12-14 15:35 | SW | Windows expressed as percentages; `--steps` override. |
| `8a96e5e` | 12-14 15:41 | SW | Four adjacent quarters of 16 steps, covering every step exactly once. |
| `e28f728` | 12-14 15:41 | SW | Runs from a pinned source export. The quarter sweeps used this revision. |
| `e0712df` | 12-14 22:13 | SW | Single-commit causal replay for question 264. |
| `c132caa` | 12-14 23:00 | W | Backup of checkpoint and window code; `experiments.md` with replay plan and Policies A and B. |

All commits are by Sarthak-Malla (git author name).

**Written after the last commit of this phase and committed on 29 December:** block size below canvas length, JSD penalty, log-probability pooling, `trajectories.jsonl` logging, 122 more lines in `experiments.md`, 134 more lines of tests.

**Also committed on 29 December:** `experiment-results-2026-12-16.md`, `gsm8k-fusion-research-brief.pdf`, `new-adaptive-fusion-plan.md`, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/`, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/cross_task_slurm.sh`, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tse/ifeval_tasks/`.

**The code that produced the block-16, HumanEval and IFEval results was not in git when those jobs ran.** It is now (`6f59495`, `d1ea9f3`).

**Tests** (`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/scripts/tests/test_tse.py`, 19 test functions, not run by me): identical views reproduce the native sampler, position/token ablation, α endpoints, window boundaries, two-GPU state transfer, block-order commits, log-probability pooling, JSD penalty keeps token and commit count, trace reconstruction, scoring.

**Prepared but never run:** four study directories in `/home/juan.guevara/naruto/tse-gsm8k-window-sweep/.logs/tse-study` (8-step and percentage windows for each pair) contain 0 completed rows. The quarter design replaced them within about 12 minutes.

---

### P4.4 Experiments in order

#### D1. Nine-arm smoke pilot (block 16, n=20), 12-08 and 12-09

- **Objective:** check the sampler and see which arms look interesting.
- **Jobs:** 466799 (prompt arms), 470135 (controls). Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-gsm8k/<arm>/<job>`.

| Arm | Flexible /20 | Strict /20 |
|---|---:|---:|
| prompt A | 12 | 4 |
| prompt B | 12 | 5 |
| value fusion (A positions, fused tokens) | 12 | 6 |
| position fusion (fused positions, A tokens) | 14 | 4 |
| full fusion | 13 | 5 |
| identical prompt, single | 9 | 6 |
| identical prompt, fused | 9 | 6 |
| T=0.7 single | 11 | 4 |
| T=1.0 + T=0.7 fused | 9 | 5 |

[V]
- **Worked:** fusing a view with itself got exactly the same questions right as the single run, so the fusion path is a no-op when it should be.
- **Limit:** n=20. One question is 5 pp. No accuracy claim is possible.
- **Led to:** an instrumented study with per-step disagreement traces.

#### D2. Failed instrumented pilots (block 16), 12-09 and 12-10

| Run | Result |
|---|---|
| `pilot`, `pilot-retry`, `pilot-gpu-check` | every arm exited 1, 0 rows |
| `pilot-cscc` | only prompt B finished: 12/20 flexible, 5/20 strict |

- Cause not recorded. The launcher later checks CUDA first and excludes bad nodes, which suggests GPU or node failures [I].
- The PNGs from these runs are blank axes.

#### D3. Full-canvas pilot (block 256, n=20), 12-10

- **Jobs:** 474611 fusion, 474612 A, 474613 B. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-full-canvas`.
- **Change:** block 16 became full canvas (block 256), so all positions compete at once. The README states the design ("TSE experiments use non-blockwise MDLM") without giving a reason. Plausible reason [I]: full canvas gives the two models the most freedom to disagree about commit order.
- **Result [V]:** flexible A 11, B 13, fusion 13. Strict 9, 8, 9. Fusion vs A +2/−0, vs B +1/−1.
- **Purpose served:** fixed the early-JSD bin edges (0.00434, 0.00495, 0.00623) before the main run.
- **Incident:** A's post-run check crashed on an ASCII decode error; re-verified after switching to UTF-8. W&B still shows the pre-fix status (section P4.8).

#### D4. Main study: two prompts, block 256, n=1,319, 12-10 to 12-11

- **Objective:** does fusing two prompts of one model beat either prompt, and does early disagreement identify the questions that benefit?
- **Why start here [I]:** same weights and tokenizer make it the cleanest test of the fusion rule.
- **Jobs:** 474656 A, 474657 B, 474654 fusion. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k`.

| Arm | Flexible | Strict |
|---|---:|---:|
| Prompt A | 720 (54.59%) | 512 (38.82%) |
| Prompt B | 681 (51.63%) | 480 (36.39%) |
| Fusion | 724 (54.89%) | 512 (38.82%) |

| Comparison, flexible | Fix / break | Difference | 95% CI | p |
|---|---|---:|---|---:|
| Fusion vs A | +82 / −78 | +0.30 pp | −1.58 to +2.18 | 0.813 |
| Fusion vs B | +116 / −73 | +3.26 pp | +1.22 to +5.30 | 0.002 |
| B vs A | +108 / −147 | −2.96 pp | | 0.017 |

[V] Strict: fusion vs A +64/−64; vs B +89/−57, p=0.010. Oracle A∪B = 828 (62.8%).

- **Disagreement is small:** mean JSD 0.00312 nats on A's path (the maximum possible is 0.693) [D: summary.json].
- **Early-JSD bins vs A (fix/break):** 21/31, 11/14, 24/12, 26/21 from lowest to highest. Only the third bin looks clearly positive.
- **Worked:** fusion protects against the weaker prompt.
- **Did not work:** no gain over the better prompt at twice the model passes. "Fusion beats B" means only "fusion beats the weaker member".
- **Led to:** which part of fusion does the work? (D5)

#### D5. Position-only vs token-only ablation (two prompts, block 256, n=1,319)

- **Objective:** split fusion into *where to commit* and *what to write*.
- **Jobs:** 476935 (position). The token job 476936 aborted because its source changed while queued; rerun as 477729 from pinned `d16d959`. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k-ablations`.

| Arm | Positions | Tokens | Flexible | Strict | vs A | p | Same final answer as A |
|---|---|---|---:|---:|---|---:|---:|
| Full fusion | fused | fused | 724 | 512 | +82 / −78 | 0.813 | |
| Position-only | fused | A | 722 | 513 | +79 / −77 | 0.936 | 964 |
| Token-only | A | fused | 715 | 508 | +6 / −11 | 0.332 | 1,278 |

[V] Full vs position-only differs on 16 grades (+9/−7).

- **Key finding of the phase:** position-only fusion reproduces nearly all of the full-fusion behaviour. Changing token values alone is almost inert.
- **Interpretation [I]:** where a position is confident enough to be committed, both views usually propose the same token, so averaging changes the ranking more than the argmax. An irrevocable change in order then alters the context for every later step.
- **Relevance to the title:** "distribution fusion" operates in practice as "commit-order perturbation" in this regime.
- **Limit:** ablated only on the two-prompt pair at block 256.

#### D6. Two checkpoints: LLaDA-8B-Instruct + LLaDA-1.5 (block 256, n=1,319), 12-11

- **Objective:** do genuinely different weights give more useful diversity than two prompts?
- **Jobs:** smokes 477119 and 477189 (n=2, identical results); full runs 477141 (B) and 477191 (fusion, two GPUs). A is reused from D4. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k`.

| Arm | Flexible | Strict |
|---|---:|---:|
| A | 720 (54.59%) | 512 (38.82%) |
| B, LLaDA-1.5 | 705 (53.45%) | 520 (39.42%) |
| Fusion | **736 (55.80%)** | 530 (40.18%) |

| Comparison, flexible | Fix / break | Difference | 95% CI | p |
|---|---|---:|---|---:|
| Fusion vs A | +84 / −68 | +1.21 pp | −0.62 to +3.04 | 0.224 |
| Fusion vs B | +101 / −70 | +2.35 pp | +0.41 to +4.29 | 0.022 |
| B vs A | +101 / −116 | −1.14 pp | | 0.342 |

[V] Strict fusion vs A +73/−55, p=0.133. Oracle A∪B = 821 (62.2%).

- **Best full-canvas result in the phase**, and the right direction, but not significant against the better member.
- Checkpoint fusion vs prompt fusion: +103/−91, p=0.43, so "checkpoints are better partners than prompts" is unproven.
- **Trace caveat:** JSD here is measured on the *fusion* path (mean 0.00229); in D4 it is on *A's* path (0.00312). The two are not directly comparable.

#### D7. Can disagreement tell us when to fuse? (analysis of D4 and D6), 12-14

Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/full-gsm8k-trajectory-review/numbers.json`.

| Fix-vs-break AUC (0.5 = chance) | Two prompts | Two checkpoints |
|---|---:|---:|
| JSD over the first 10% of fill | 0.590 | 0.446 |
| JSD at the first step | 0.521 | 0.449 |
| Top-token disagreement | 0.545 | 0.493 |

[D]
- Net gain by early-JSD quintile, low to high. Prompts: −2.65, −3.41, +0.38, **+8.33**, −1.14 pp. Checkpoints: **+4.55**, +1.52, −1.14, −0.76, +1.90 pp.
- The best quintile is the fourth for one pair and the lowest for the other. With 10 uncorrected comparisons this is not a usable rule.
- JSD does track *difficulty* for the prompt pair: A's own accuracy climbs 35.2, 47.7, 55.7, 60.6, 73.8% across quintiles. Higher disagreement goes with *easier* questions, the opposite of the intuitive story. The checkpoint pair leans the other way (see D8 figures).
- **Conclusion:** averaged JSD is not a selector. Any adaptive method needs another signal.

**Undocumented side analysis: late-branch selector** (`late_branch.py`, `late-branch.json`, 12-15; not mentioned in any .md). Offline rule: keep A; if A has no answer use B; if last-quarter fusion differs from A, accept it only if standalone B agrees.

| Pair | Policy | vs A | p | Estimated passes | Repair of missing answers only |
|---|---:|---|---:|---:|---:|
| Prompts | 737 | +19 / −2 | 0.0002 | 97.8 | 733 (+13 / −0) |
| Checkpoints | 746 (56.56%) | +29 / −3 | 2.6e-6 | 98.1 | 738 (+18 / −0) |

[V] Much of the gain is filling in A's 26 missing answers. Post hoc on test data. Against full checkpoint fusion: +78/−68, p=0.456.

#### D8. Early-only vs late-only fusion (block 256, n=1,319), 12-14

- **Objective:** is fusion more useful while the canvas is empty, or after structure exists?
- **Definition:** early = under 10% filled (steps 0–6, 7 B passes). Late = steps 7–63 (57 B passes).
- **Jobs:** 486198 to 486201. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows`, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-fusion-windows`.

| Pair | Schedule | Flexible | Strict | vs A | p |
|---|---|---:|---:|---|---:|
| Prompts | Early | 715 (54.21%) | 513 | +62 / −67 | 0.725 |
| Prompts | Late | 727 (55.12%) | 515 | +42 / −35 | 0.494 |
| Prompts | Full | 724 | 512 | +82 / −78 | 0.813 |
| Checkpoints | Early | 719 (54.51%) | 526 | +46 / −47 | 1.0 |
| Checkpoints | Late | 734 (55.65%) | 518 | +53 / −39 | 0.175 |
| Checkpoints | Full | 736 | 530 | +84 / −68 | 0.224 |

[V]
- **Seven early fused steps cause most of the churn** (129 of full fusion's 160 flips in count for prompts) with no net gain.
- Late fusion leans positive in both pairs. Late vs early: p=0.40 (prompts), p=0.248 (checkpoints).
- **Confound:** 7 vs 57 passes. This is why the equal-budget sweep followed.

#### D9. Equal-budget quarter sweep (16 fused steps each, block 256, n=1,319), 12-14 to 12-15

- **Objective:** remove the budget confound.
- **Jobs:** prompts 486545_0–3, checkpoints 487445_0–3. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters`, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-window-sweep-quarters`.

| Fused quarter | Prompts | vs A | p | Checkpoints | vs A | p |
|---|---:|---|---:|---:|---|---:|
| 0–25% | 720 | +71 / −71 | 1.0 | 723 (54.81%) | +59 / −56 | 0.852 |
| 25–50% | 722 | +8 / −6 | 0.791 | 715 (54.21%) | +7 / −12 | 0.359 |
| 50–75% | 718 | +5 / −7 | 0.774 | 726 (55.04%) | +13 / −7 | 0.263 |
| 75–100% | 722 | +10 / −8 | 0.815 | **731 (55.42%)** | **+19 / −8** | **0.052** |

[V] Strict, Q1 to Q4: prompts 513, 516, 508, 511; checkpoints 526, 506, 517, 514.

- **Solid:** the first quarter flips 115 to 142 answers; each later quarter flips 12 to 27. Early commits determine the outcome.
- **Suggestive only:** last-quarter checkpoint fusion has the best fix-to-break ratio (19:8) with a quarter of the extra passes. Its CI (+0.06 to +1.61 pp) excludes zero while the exact test gives 0.052; with eight windows tested it does not survive correction.
- Post hoc: checkpoint Q4 vs Q2 +31/−15, p=0.026. Q4 vs full fusion +64/−69.

#### D10. Trajectory error audit, 12-14

Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/trajectory-error-audit/` (`audit.py`, `audit-summary.json`, `question-events.csv`).

- **First divergence is a position change.** Across the six complete cohorts with comparable logs, the first different commit changed positions only in **227/232 breaks and 230/231 fixes** [V]. Commit order drives successes as much as failures.
- **The scored answer is written very early.** In the Prompt-early, Prompt Q1, Prompt Q4 and Checkpoint-early runs, the median step at which the final number is fixed is 10 to 14 of 64. For responses with parseable equations, the answer was committed before the first equation in about 55 to 59% of cases [D: audit-summary.json].
- **Interpretation [I]:** under full-canvas decoding the model often fills the answer slot before the reasoning. This is a plausible main cause of the 54.6% baseline and of the block-16 gain. It was not tested directly.
- Inconsistent arithmetic is much more common in wrong answers: Prompt-early 207 of 412 wrong vs 39 of 486 correct responses with parseable equations [D].
- **Stale data warning:** the audit ran while Checkpoint-late had 1,129 of 1,319 rows (marked †), and it has no checkpoint quarters. Quote the complete cohorts only.
- For Q4 runs the first divergence is unobservable because the reference trace stops at step 47.

#### D11. Causal replay of one commit (question 264), 12-15

- **Objective:** move from correlation to causation: can one early position swap flip an answer?
- **Jobs:** 487766 failed (conda deactivation under `set -u`); **490261** succeeded. Output: `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-commit-replay-264/job-490261/`.
- **Question:** Carmen has $100, Samantha $25 more, Daisy $50 more than Samantha; gold 400.
- **Intervention:** at step 0, replace A's commit of the end token at position 249 with " is" at position 248. The other three commits and all later steps are A's.

| Branch | Result |
|---|---|
| Control | $400, text identical to the archived run |
| One swap | $375 ("100 + 125 + 175 = 375") |

[V] **One commit out of 256 is enough to change the answer.** n=1, chosen because it was a known break: this proves possibility, not frequency. The planned batch over fixes, breaks and unchanged questions was never run.

#### D12. GSM8K with 16-token blocks, two checkpoints (n=1,319), 12-15 to 12-17

- **Objective:** does fusion help when decoding is ordered left to right, and do other fusion rules do better?
- **Output:** `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/gsm8k-block16/gsm8k/`. A 490524, B 490525, fusion 490526 (repeats 491747, 491748, 491746 gave identical responses on all 1,319, so determinism holds). Log-probability 490645. JSD penalty 490596.

| Arm | Flexible | Strict |
|---|---:|---:|
| A | 909 (68.92%) | 528 (40.03%) |
| **B, LLaDA-1.5** | **933 (70.74%)** | **612 (46.40%)** |
| Arithmetic fusion | 931 (70.58%) | 561 (42.53%) |
| Log-probability fusion | 931 (70.58%) | 551 (41.77%) |
| JSD penalty, λ=0.1 | 928 (70.36%) | 557 (42.23%) |

| Comparison | Fix / break | Difference | p |
|---|---|---:|---:|
| Fusion vs A, flexible | +154 / −132 | +1.67 pp | 0.214 |
| Fusion vs B, flexible | +120 / −122 | −0.15 pp (CI −2.46 to +2.16) | 0.949 |
| Log-prob vs B, flexible | +118 / −120 | −0.15 pp | |
| Log-prob vs fusion, flexible | +25 / −25 | 0.00 pp | 1.0 |
| JSD vs B, flexible | +117 / −122 | −0.38 pp | 0.796 |
| **Fusion vs B, strict** | +135 / −186 | **−3.87 pp** | **0.005** |
| Log-prob vs B, strict | +138 / −199 | −4.62 pp | 0.001 |
| JSD vs B, strict | +131 / −186 | −4.17 pp | 0.002 |

[V] How fusion treats each A/B outcome group:

| Group | n | Fusion right |
|---|---:|---:|
| Both right | 771 | 701 (loses 70) |
| Only A right | 138 | 76 |
| Only B right | 162 | 110 |
| Both wrong | 248 | 44 |

- **Averaging sometimes breaks consensus:** 70 losses where both agreed on a correct result vs 44 recoveries.
- **Oracle:** A∪B 1,071 (81.20%); A∪B∪fusion 1,115 (84.53%).
- **Strict loss:** B is better at the "The answer is X." format, and fusion dilutes it.
- **The JSD penalty was not a real test.** It changed the chosen slots in 105 of 84,416 steps (0.12%) and left 1,294 of 1,319 responses identical. Mean eligible JSD (0.002) × λ (0.1) is about 0.0002 against confidences near 0.85. The conclusion is "λ was far too small", not "agreement-based ordering fails". `experiments.md` proposes λ=0.2 as the next value; on these magnitudes that would also be far too small [I].
- **Block-size effect** (256→16): A +14.33, B +17.29, fusion +14.78 pp flexible; +1.21, +6.97, +2.35 pp strict.
- **The better member changed:** A leads at block 256, B at block 16.
- **Never finished:** all two-prompt block-16 arms (prompt B, fusion, log-prob, JSD).
- **Cost:** about 4.8 s per question for a single model, 9.5 s for fusion.

#### D13. HumanEval (n=164), 12-15

Jobs 490455 to 490457, `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/humaneval`.

| Arm | Pass@1 |
|---|---:|
| A | 40 (24.39%) |
| B | 43 (26.22%) |
| Fusion | **45 (27.44%)** |

[V] Fusion vs B +12/−10, p=0.832. Fusion vs A +12/−7, p=0.359. Seven problems pass only under fusion; two pass under both models and fail under fusion.
- Highest observed score, but it is two problems on n=164. Do not present it as a win.
- The A baseline is about half the repo's reproduced 47.0% (section P4.2.4).

#### D14. IFEval (n=541), 12-15 to 12-16

Smoke 490408 failed on a dataset-library error; replaced by a local JSONL task (smoke 490940 passed). A 491020, B 491021, fusion 491022 in two shards of 271 and 270. `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-task/ifeval`.

| Arm | Strict prompt | Loose prompt | Strict instruction (of 834) |
|---|---:|---:|---:|
| A | 209 (38.63%) | 216 | 417 |
| **B** | **247 (45.66%)** | **255** | **466** |
| Fusion | 226 (41.77%) | 235 | 436 |

[V]
- Fusion vs A +37/−20, +3.14 pp, p=0.033. **Fusion vs B +26/−47, −3.88 pp, p=0.019.** B vs A +64/−26, p=0.0001.
- Clean negative: when one member is clearly stronger, a fixed 50/50 average pulls it down.
- **Major validity problem, not in any project document [V]:** responses are truncated. Median length is 13 (A), 20 (B) and 15 (fusion) words; 230, 157 and 200 of 541 are under 10 words. Document 0 asks for 300+ words and gets "Raymond III, Count of Tripoli, was a noble". An end token is committed at step 0 in 541, 538 and 539 of 541 responses.
- B's lead tracks its longer outputs, so these scores partly measure early stopping. Rerun with end-token control before using IFEval as evidence about instruction following.

#### D15. First-divergence analysis of the completed runs, 12-16

`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/`.

| Comparison | Median first changed step, fix / break | Positions-only first change, fix / break |
|---|---|---|
| GSM8K block 16, fusion vs B | 5 / 5 | 88/120, 91/122 |
| Log-prob vs arithmetic | 17 / 23 | 8/25, 8/25 |
| HumanEval, fusion vs B | 6.5 / 5.5 | 12/12, 10/10 |
| IFEval, fusion vs B | 1 / 1 | 26/26, 46/47 |

- Commit order is also the main first difference beyond block 256, though at block 16 the share falls to 179 of 242 (74%): fewer positions compete, so token changes matter more.
- Log-probability pooling differs from averaging mostly by token (33 of 50 flips) and nets zero.
- On IFEval the first change involves only end tokens in 24 of 26 fixes and 40 of 47 breaks, consistent with the truncation problem.

#### D16. Selective cascade (offline, no new inference), 12-17

`/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/README.md`, `gsm8k.csv`, `ifeval.csv`.

**Rule:**
1. Run B at block 16. If its explicit and last-number answers agree, stop.
2. Run A at block 16. If invalid or equal to B, keep B.
3. Run A at block 256. If it matches A16, return A16; if it matches B16 or is invalid, keep B.
4. Run fusion at block 16. If it repeats A16 or A256, return that; otherwise keep B.

| Policy | Flexible | Strict | vs B16 | Mean passes |
|---|---:|---:|---|---:|
| B16 alone | 933 (70.74%) | 612 | | 64 |
| Fusion alone | 931 (70.58%) | 561 | +120 / −122 | 128 |
| Stop after step 3, **no fusion** | 965 (73.16%) | 627 | +34 / −2 | 101.5 |
| B256 as step 4, **no fusion** | 976 (74.00%) | 634 | +56 / −13 | 108.0 |
| **Fusion as step 4** | **980 (74.30%)** | 635 | +53 / −6 | 114.5 |
| No early exit | 1,018 (77.18%) | 653 | +101 / −16 | 175.8 |

[V] I re-implemented the cascade and reproduced every number. 772 questions stop at step 1, 321 at step 2, 92 at step 3, and 134 reach fusion.

- Fusion adds 15 questions over stopping at step 3, and 4 over a plain extra B run (+20/−16, p=0.62). The project's own README says the same.
- **My extra check [V, post hoc]:** simple majority votes with B16 as default do as well or better at higher cost: {B16, A16, A256} 993 (75.28%) at 192 passes; {B16, A16, A256, fusion} 1,018; adding B256 to that, 1,023 (77.56%). The gain looks like self-consistency across schedules.
- **p-values such as 1.8e-10 are not valid evidence**: the rule was chosen on the same 1,319 questions.
- IFEval variant (switch only when B visibly violates a detectable constraint): 252 with A as challenger (+5/−0), 253 with fusion (+6/−0). Only 9 to 10 switches.

#### D17. Written plans (no results)

- `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/experiment.md`: one-fork order intervention, remasking test, release rule based on a sign test, end-of-text early stop (cascade 114.5→106.0 passes). Its power estimate (about 3,100 questions for a 1 pp gain at 5% discordance) matches a one-sided test; two-sided needs about 3,900 by my arithmetic. GSM8K has 1,319.
- `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/new-adaptive-fusion-plan.md`: appears to be a saved AI-assistant dialogue. It proposes an adaptive controller, then concedes **heavy overlap with TIE** ("Who Should Lead Decoding Now? Tracking Reliable Trajectories for Ensembling Masked Diffusion Language Models"), quotes TIE at 83.62 on GSM8K vs LLaDA 78.77 [D, not verified against the paper], and pivots to decision-level collaboration with TIE as a mandatory baseline.
- `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/experiments.md`: Policy A (conservative position swaps) and Policy B (selective token changes). Not implemented.

---

### P4.5 Master results table

GSM8K rows are flexible exact match, n=1,319. "vs best single" compares with the better standalone in the same regime. Percentages in brackets.

| # | Setting | Method | Correct | Strict | vs best single | p | B passes |
|---|---|---|---:|---:|---|---:|---:|
| D4 | b256 | A alone | 720 (54.59) | 512 | reference | | 0 |
| D4 | b256 | Prompt B alone | 681 (51.63) | 480 | +108 / −147 | 0.017 | |
| D4 | b256 prompts | Full fusion | 724 (54.89) | 512 | +82 / −78 | 0.813 | 64 |
| D5 | b256 prompts | Position-only | 722 (54.74) | 513 | +79 / −77 | 0.936 | 64 |
| D5 | b256 prompts | Token-only | 715 (54.21) | 508 | +6 / −11 | 0.332 | 64 |
| D8 | b256 prompts | Early only | 715 (54.21) | 513 | +62 / −67 | 0.725 | 7 |
| D8 | b256 prompts | Late only | 727 (55.12) | 515 | +42 / −35 | 0.494 | 57 |
| D9 | b256 prompts | Q1 | 720 (54.59) | 513 | +71 / −71 | 1.0 | 16 |
| D9 | b256 prompts | Q2 | 722 (54.74) | 516 | +8 / −6 | 0.791 | 16 |
| D9 | b256 prompts | Q3 | 718 (54.44) | 508 | +5 / −7 | 0.774 | 16 |
| D9 | b256 prompts | Q4 | 722 (54.74) | 511 | +10 / −8 | 0.815 | 16 |
| D6 | b256 | LLaDA-1.5 alone | 705 (53.45) | 520 | +101 / −116 | 0.342 | |
| D6 | b256 checkpoints | Full fusion | **736 (55.80)** | 530 | +84 / −68 | 0.224 | 64 |
| D8 | b256 checkpoints | Early only | 719 (54.51) | 526 | +46 / −47 | 1.0 | 7 |
| D8 | b256 checkpoints | Late only | 734 (55.65) | 518 | +53 / −39 | 0.175 | 57 |
| D9 | b256 checkpoints | Q1 | 723 (54.81) | 526 | +59 / −56 | 0.852 | 16 |
| D9 | b256 checkpoints | Q2 | 715 (54.21) | 506 | +7 / −12 | 0.359 | 16 |
| D9 | b256 checkpoints | Q3 | 726 (55.04) | 517 | +13 / −7 | 0.263 | 16 |
| D9 | b256 checkpoints | Q4 | 731 (55.42) | 514 | +19 / −8 | 0.052 | 16 |
| D12 | b16 | LLaDA-1.5 alone | **933 (70.74)** | **612** | reference | | |
| D12 | b16 | A alone | 909 (68.92) | 528 | +138 / −162 | 0.184 | |
| D12 | b16 checkpoints | Arithmetic fusion | 931 (70.58) | 561 | +120 / −122 | 0.949 | 64 |
| D12 | b16 checkpoints | Log-prob fusion | 931 (70.58) | 551 | +118 / −120 | n.s. | 64 |
| D12 | b16 checkpoints | JSD penalty 0.1 | 928 (70.36) | 557 | +117 / −122 | 0.796 | 64 |
| D16 | b16+b256, **tuned on test** | Cascade | 980 (74.30) | 635 | +53 / −6 | not valid | |
| D13 | HumanEval, n=164 | A / B / fusion | 40 / 43 / 45 | | +12 / −10 | 0.832 | 128 |
| D14 | IFEval, n=541 | A / B / fusion | 209 / 247 / 226 | | +26 / −47 | **0.019, worse** | 320 |

---

### P4.6 What worked

1. **A sound experimental instrument.** Paired design, pinned source and snapshots, deterministic runs (three duplicate pairs identical on all 1,319 questions), full commit logs, no-op control.
2. **The position/token decomposition (D5).** The clearest scientific result: fusion acts through commit order.
3. **The causal demonstration (D11).** One swapped commit at step 0 changes a correct answer to a wrong one.
4. **Fusion is safer than picking the weaker member.** p=0.002 vs prompt B; p=0.022 vs LLaDA-1.5 at block 256; p=0.033 vs A on IFEval. Useful only if you cannot tell in advance which model is better.
5. **Late checkpoint fusion is the most promising schedule** (Q4 +19/−8 with 16 extra passes). A hypothesis, not a result.
6. **Measured headroom.** Oracle 81.20% vs best single 70.74% at block 16.
7. **Selecting among complete answers recovered some of it** (cascade +3.56 pp, exploratory).

### P4.7 What did not work

| Idea | Outcome | Status |
|---|---|---|
| Averaging beats the best member | No significant gain in 5 settings; significantly worse on IFEval and on strict GSM8K b16 | Refuted as a general claim in this regime |
| Early JSD tells when to fuse | AUC 0.590 / 0.446, opposite patterns by pair | Refuted for averaged JSD |
| Fusing early shapes better solutions | Heavy churn, zero net | No support |
| Fusing token values | 17 grade flips, net −5 | Nearly inert |
| Geometric instead of arithmetic pooling | 931 vs 931 | No difference |
| JSD penalty on slot choice | Changed 0.12% of steps | **Untested in effect**: λ too small |
| Fusion inside the cascade | +4 over an extra B run, p=0.62 | Not shown to be needed |
| Two-prompt fusion at block 16 | Runs not completed | Unknown |

---

### P4.8 W&B cross-check

Source: `/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/evidence/runs_dllm-ensemble.jsonl`, compared key by key with each local `summary.json`.

| Row | W&B run | Fusion vs A | Fusion vs B | Match with local |
|---|---|---|---|---|
| 81 | pilot-comparison | 0 / 0 | 0 / 0 | all 10 metrics identical |
| 82 | pilot-retry-comparison | 0 / 0 | 0 / 0 | all 11 identical |
| 89 | pilot-cscc-comparison | 0 / 0 | 0 / 0 | W&B also has `exit_status` 1 for fusion and prompt A; missing locally. No accuracy difference |
| 90 | pilot-full-canvas-comparison | +2 / −0 | +1 / −1 | W&B has prompt A `exit_status` 1 and `final` False; local has 0 and True. This is the UTF-8 re-verification of D3, done after the upload. One source checksum (`study.py`) differs for the same reason [I] |
| 91 | main-full-gsm8k-comparison | +82 / −78 | +116 / −73 | all 51 identical; non-pilot +80/−78 and +115/−72 |

**No accuracy, fix or break count differs.** The zeros in rows 81, 82 and 89 are failed runs, not null results. W&B marks them "finished" because the reporting job finished.

---

### P4.9 What to fix, in priority order

**Before the defense, no GPU:**
1. Done on 29 December: the sampler code and result files are committed.
2. Make the D5 figure (82/78, 79/77, 6/11).
3. Regenerate the stale checkpoint-quarter and audit figures from complete data.
4. Prepare a one-line explanation of the low baseline.

**Next experiments (you submit these):**
1. Fusion vs both members at one token per step with end-token control, to test whether the null result holds at a normal baseline.
2. Position-only vs token-only on the checkpoint pair at block 16.
3. A JSD penalty scaled to matter, with λ chosen on development data from the share of slots changed.
4. The replay batch over fixes, breaks and unchanged questions.
5. Frozen cascade vs majority vote at matched passes on unseen questions.
6. IFEval rerun with truncation fixed.

---

### P4.10 Discrepancies and uncertainties

**Documents vs data**
- Every headline count I checked in the project documents matches the raw outputs.
- `experiment-results-2026-12-16.md` lists both JSD arms as unfinished. The checkpoint one finished on 12-17 (928 / 557) and appears only in `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/selective-fusion/README.md`. The prompt one has no result.
- `experiments.md` still says no block-16 results exist; outdated.
- Document CIs are bootstrap, mine are normal approximations; differences are a few hundredths of a pp.
- The late-branch analysis (D7) and the IFEval truncation (D14) are in no project document.

**Threats to validity**
- All tuning, bins, windows and policies used GSM8K *test* questions, and no multiple-comparison correction was applied anywhere.
- The 20 pilot questions are part of the 1,319. Excluding them changes nothing material (vs A +80/−78).
- LLaDA-1.5 derives from LLaDA, so partner diversity is low; the null result may not extend to unrelated models.
- JSD is averaged over all masked positions, many of which end up as padding after the end token. That may dilute the signal [I], so a content-only JSD could behave differently.

**Could not determine**
- Why the 12-09 pilots failed (no logs kept).
- Why block 256 was chosen for the main study.
- Whether the missing two-prompt block-16 jobs were submitted, cancelled or failed.
- How much of the baseline gap comes from commit rate, end-token handling or canvas length.
- TIE's quoted scores (not checked against the paper).

---

## Phase 5. Does the second model bring information, or only a disturbance? (17 to 22 December)

**Where.** `/home/juan.guevara/naruto/dllm-counterfactual`, branch `counterfactual-transfer`. The code was committed on 29 December. Plans, research notes and results are git-ignored.

### P5.1 The phase in one page

**Question.** When two diffusion language models decode the same problem, does the second model supply *information* that makes the first model's final answer more often correct? Or does it only disturb the first model?

**Why "counterfactual".** Freeze a half-written answer. Make two copies. Change one thing in one copy. Let the *same* model finish both. Any difference in the final grade was caused by that one change. This is stronger than comparing two complete runs, where everything differs at once.

**Answer, as supported by the data**

1. **The two models do solve different problems.** On 64 GSM8K questions, one solved 7 that the other missed and lost 4 the other way. On 64 HumanEval, 4 and 7 [V]. So there is something to gain in principle.
2. **No experiment here turned that into a reliable gain over a single model.** E02, E09, E13, E14 and E15 each tested a different way to pass information. None beat its control.
3. **Most fixes came from the disturbance, not from the second model.** The same fixes usually appeared when the model used its own alternative, a random edit, or even a deliberately wrong hint.
4. **Spending the extra compute on one model works better.** Halving the tokens committed per step raised LLaDA-1.5 from 72 to 81 of 96 on GSM8K, 20 to 31 of 96 on HumanEval, 34 to 43 of 90 on MATH-500 integers and 15 to 33 of 90 on MBPP [V]. This costs about the same number of passes as running two models.
5. **A second model helps when it is right and the first is wrong, and hurts in the mirrored case.** On math the two effects nearly cancel (E14: 52 fixes, 55 breaks [V]). We found no signal available during decoding that tells the two cases apart.

**What this means for the thesis (Trajectory-Space Ensembling, TSE).** These experiments do not test the full TSE averaging method directly, apart from one single-step version inside E02. They explain *why* unconditional fusion tends to break even, and they set the standard TSE has to meet: beat a single model **given the same number of model passes**.

**Scope limits.** Every cohort is small (64 to 128 prompts per task). Most results are "no gain detected", not "proved zero". No claim covers all model pairs.

---

### P5.2 Vocabulary to use aloud

| Term | Plain meaning |
|---|---|
| Masked diffusion LM | Starts from an answer made entirely of blanks (masks) and fills several blanks per step, in any order |
| Canvas | The partly filled answer at a given moment |
| Commit | Permanently fill a blank. It is never revised |
| Block size 16 | Blanks are filled 16 at a time, left to right by block. Inside a block the order is free |
| Commits per step (*k*) | How many blanks are filled after each model call. Small *k* = more calls, more careful |
| "16/4" | Block 16, 4 commits per step. The default here |
| Forward pass / call | One run of the network. The unit of cost |
| **A** | LLaDA-8B-Instruct |
| **B** | LLaDA-1.5, normally the main ("receiver") model |
| **Dream** | Dream-v0-Instruct-7B. A different model family with a different tokenizer |
| Fix | The control got it wrong and the changed version got it right |
| Break | The control got it right and the changed version got it wrong |
| Net | (fixes − breaks) / prompts, in percentage points (pp) |
| Bootstrap 95% interval | Range of plausible net effects, from resampling prompts |
| Exact paired test | If a change did nothing, fixes and breaks should be a coin toss. The p-value asks how surprising the split is |
| Holm correction | Makes p-values stricter because several tests were run |
| Oracle | A cheat that looks at the correct answer to choose. It shows the ceiling, never a usable method |
| D0 / D1 / D2 / D3 | On the same canvas, A and B propose: identical moves / different positions / different tokens at a shared position / both |

---

### P5.3 Master table

GPU-hours are my sum of (end − start) × number of GPUs from the run manifests [I]. The total is about 27 job-hours and 44 GPU-hours. It omits two legacy jobs without manifests (497301, 497508).

| ID | Date | Question in one line | Data | Key result | Verdict | GPU-h |
|---|---|---|---|---|---|---:|
| E00 | 12-17 | When A and B see the same canvas, how do they disagree? | 1,319 saved GSM8K pairs | 80% of disagreements are about position only, and 59% of those vanish by block end | Descriptive | 0 |
| E01 | 12-17 | Does the fork-and-finish code work? | 4 GSM8K | Runs. A never proposed a different token | Passed (operability) | 0.9 |
| E02 | 12-18 | Does A's choice of position or token beat B's own alternative? | 64 + 64 | Position 2 fixes / 2 breaks on each task | **No gain** | 4.0* |
| E03 | — | Same test on IFEval | — | Never run | Not run | — |
| E04–E06 | — | Repeated edits, a learned policy, speed-ups | — | Never run. Folded into E09/E10 | Not run | — |
| E07 | 12-19 | Do A and B solve different questions? | 64 + 64 | A-only 7 and 4, B-only 4 and 7 | **Yes, both ways** | 0.2 |
| E08 | 12-19 | Can early signals say which model to trust? | same 64 + 64 | Best adjusted p = .59 and .61 | **No signal found** | 0 |
| E09a | 12-19/20 | Can any single edit rescue B? | 96 + 96 | GSM8K delay 11/5, random 14/8 | Opportunity exists, no reliable net gain | 6.0 |
| E09b/c | 12-20 | Does adding A's signals predict useful edits? | same | Error got worse with A (.0452 vs .0447) | **Failed** its rule | 0 |
| E09d | 12-20 | Where do the fixes come from? | same | Deferred token unchanged in 27 of 38 math fixes | Timing hypothesis | 0 |
| E09e/f | 12-20 | Does *when* a token is written matter? | same, 755 states | Forced restore 11/4 math, 0/1 code | Sensitive, no established gain | 0.7 |
| E09g | 12-20 | Does entropy change predict fix vs break? | same | No portable sign | **No rule** | 0 |
| E09h | 12-20 | Does a fixed delay schedule work on new data? | 90 MATH + 90 MBPP | 3/1 and 1/1 | **Failed** | 1.0 |
| E09i | 12-20 | How do block size and commits per step matter? | 372 prompts, 4 tasks | Fewer commits per step is much better | **Clear positive finding** | 6.9 |
| E10 | — | Sequential correction policy | — | Entry rule not met | Not run | — |
| E11 | 12-20 | Does a short-lived hint help, and must it be true? | 64 GSM8K + 64 MBPP | True vs false hint: 0/0 and 2/1 | **Failed** | 0.9 |
| E12 | 12-20 | Is the hint only helping with format? | 64 MBPP + 53 GSM8K | True = false hint, 20/64 each | **Failed** | 0.5 |
| E13 | 12-20 | Can A pick the best of B's own drafts? | 96 + 96 | A and B picked the same draft 33 of 34 times | **Failed** | 1.8 |
| E14 | 12-21 | Does a 16-token block from the other family help? | 96 + 96, both directions | Cross vs self 52/55 math, 9/15 code | **No gain** | 3.6 |
| E15 | 12-21/22 | Does repeated hidden-state feedback from Dream help? | 128 × 3 tasks | Live 208, LLaDA alone 214 of 384 | **Failed** its screen | 17.4 |
| E16 | 12-21 | When *could* joint evidence change a decision? | saved E09 states | About 30% of steps are open. Simple margins work as well | Theory only | 0 |
| E17 | 12-21 | Can two models agree on an outcome while keeping private paths? | theory + 600 toy cases | Exact law equals "pool the answer first" | Kept as reference | 0 |
| E18 | 12-21 | Is there enough shared support for E17 on real paths? | saved E14 paths | 8 possible math repairs, 0 on code | **Failed** its rule | 0 |

\* Excludes legacy shard 0 (job 497508), which has no manifest.

#### Pre-set pass rules and outcomes

| ID | Rule written beforehand | Outcome |
|---|---|---|
| E09b/c | A+B features beat both controls, improve in ≥3 of 4 folds, and raise realized net effect. HumanEval needs ≥5 fixed and ≥5 broken prompts | Failed. A helped in 2 of 4 folds. HumanEval had 1 and 1 |
| E09h | Better on both tasks against both controls, adjusted p < .05 | Failed, all adjusted p = 1 |
| E11 | True hint beats bare, unrelated and wrong hints on both tasks after Holm | Failed |
| E12 | On code, true result beats both call-only and wrong result after Holm | Failed |
| E13 | An oracle over eligible drafts gains ≥5 pp per task | Failed: 3 and 0 extra correct of 96 |
| E15 | Net gains over both standalones on ≥2 task families, plus pooled gains over 8 controls | Failed: 0 families |
| E18 | ≥5 repair opportunities per model on both tasks | Math passed, code failed, so overall failed |

---

### P5.4 What prompted this phase

The earlier phase averaged A and B at every step on GSM8K. The averaged run scored 931 of 1,319 against 933 for B alone, with **120 fixes and 122 breaks** (`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/plan/background/README.md` [D]; totals 909/933/931 [J] in `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings/E17_agreement.json`).

- Averaging changed 242 grades and gained nothing overall.
- In 179 of those 242 changes, the first difference was *which positions* were filled, not which tokens [D].
- An after-the-fact answer selector reached 980 of 1,319. But the rule was designed on the same test outputs, and using B at block 256 instead of the fusion run gave 976 [D]. It cannot be reported as a confirmed result.

So you asked a sharper question: at one exact moment, does the second model's suggestion help?

**Two models used.** A and B share a vocabulary, so tokens can be swapped directly. Dream does not, so E14 and E15 needed a text or hidden-state bridge.

---

### P5.5 The experiments in order

#### E00. How do two models disagree on the same canvas? (12-17, CPU only)

- **Objective.** Describe disagreement before intervening.
- **Method.** Take saved A and B runs on all 1,319 GSM8K test questions (jobs 490524, 490525). Find every step where both had *exactly* the same canvas. Compare what each committed next. Script: `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/analysis/audit.py`.
- **Results** (`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/results/shared.json` [V] for event counts):

| Type of disagreement | First one per question | All events | Same canvas again by block end |
|---|---:|---:|---:|
| Position only | 1,032 | 2,118 | 1,252 (59.1%) |
| Token only | 230 | 432 | 0 |
| Both | 57 | 84 | 0 |

- Matched states: 12,738. Every one of the 1,319 questions had at least one disagreement (1,032 + 230 + 57 = 1,319).
- Of 2,264 content tokens A wrote earlier than B, B later wrote the same token 1,742 times (76.9%).
- **Learnt.** Most disagreement is about *order*, and much of it washes out. Token disagreement never washes out, because commits are permanent.
- **Limits.** Observational. The two runs continued separately, so nothing here is causal.
- **Led to.** E01 and E02: actually intervene.

#### E01. Smoke test (12-17)

- **Objective.** Check the fork-and-finish code on real models. It is not an accuracy test.
- **Method.** GSM8K train questions 100–103. At the first eligible disagreement, try eight versions: untouched, delay, random position, B's own next choice, A's position with B's token, A's position with A's token, A's token directly, and a one-step average. B finishes each.
- **Jobs**

| Job | Outcome |
|---|---|
| 497861 | Cancelled after about 24 minutes while still loading the checkpoint. No rows. Its manifest says exit code 0 but state "invalid" [V] |
| 497301 | Completed, same grades. Superseded, kept as a repeat |
| 497982 | The accepted run |

- **Results** [V from `/home/juan.guevara/naruto/dllm-counterfactual/.logs/cf-transfer-497982.out`]. Untouched and random: 4/4. The other six: 3/4, all failing question 100 (they computed 36 − 21 as 5 [D]). Question 101 had no eligible disagreement.
- **Learnt.** The code works. In all three forks A proposed the **same token** as B, so A's token content was never tested.
- **Led to.** E02, with an explicit count of how often A's suggestion is really different. A planned 256-question version was dropped.

#### E02. Whose alternative is better, A's or B's? (12-18)

- **Objective.** Separate three possible benefits: having a second look at all, A's choice of *position*, and A's choice of *token*.
- **Method.** B writes a reference answer. Split it into quarters and pick up to one disagreement state per quarter. Keep three of B's four commits and replace the fourth:

| Arm | Position from | Token from |
|---|---|---|
| Self-correction (control) | B | B |
| Position transfer | A | B |
| Context transfer | A | A |

  B finishes every branch. Position − self isolates A's position. Context − position isolates A's token.
- **Data.** GSM8K train 100–163 and 64 HumanEval problems. 234 and 245 trials. 16/4, 256 and 512 tokens.
- **Jobs.** 497508 (legacy log), 499896, 499965, 500223, 500448, 499201.
- **Results** [V]:

| Comparison | GSM8K fixes / breaks | HumanEval fixes / breaks |
|---|---:|---:|
| **A's position vs B's own alternative** | **2 / 2** | **2 / 2** |
| A's token vs B's token, only where they differ | 1 / 0 (11 cases) | 0 / 0 (8 cases) |
| Context transfer vs untouched B | 6 / 5 | 2 / 1 |
| Self-correction vs untouched B | 5 / 5 | 2 / 1 |
| Random position vs untouched B | 6 / 9 | 1 / 3 |

  Untouched B: 49/64 and 17/64.
- At the replacement slot, A preferred a different token in only 24 of 666 eligible GSM8K states and 57 of 1,319 HumanEval states [V].
- **Extra check relevant to the thesis [I, computed from raw rows].** E02 contains a **single-step version of TSE averaging** (the `pool` arm). It changed B's move in 274 of 479 trials. The final grade changed in 9 of those: **5 fixes, 4 breaks**. The docs do not highlight this.
- **Verdict.** No net benefit from A.
- **Learnt.** Swapping in A's choice does what B's own second choice does. A and B, being the same family, rarely offer different content.
- **Limits.** Too few grade changes to estimate a small effect. Shard 0 has no manifest or source version. One edit per trajectory says nothing about repeated edits.
- **Led to.** E07: is there anything to transfer in the first place?

#### E03, E04, E05, E06. Planned, never run

E03 (IFEval), E04 (repeated edits), E05 (learned policy) and E06 (speed from agreement) exist only as plans. There is no `results/E03` folder [V]. Say "not run", never "failed".

#### E07. Do the models solve different questions? (12-19, job 500992)

- **Objective.** If A solves nothing B misses, fusion is pointless.
- **Method.** Run A alone on E02's 128 prompts and cross-tabulate with B's saved grades.
- **Results** [V, matches `/home/juan.guevara/naruto/dllm-counterfactual/.logs/cf-standalone-500992.out`]:

| Task | Both | Only A | Only B | Neither | Oracle |
|---|---:|---:|---:|---:|---:|
| GSM8K | 45 | 7 | 4 | 8 | 56/64 |
| HumanEval | 10 | 4 | 7 | 43 | 21/64 |

- A perfect chooser would gain 4 questions over the better single model on each task.
- On questions only A solved, transferring A's choice in E02 recovered 2 GSM8K questions (3 of 26 trials), but B's own alternative recovered all three trials too [D].
- **Verdict.** Complementarity is real and goes both ways.
- **Learnt.** The gap is not a lack of complementary skill. It is getting that skill across.
- **Led to.** E08.

#### E08. Can we tell early which model to trust? (12-19, CPU)

- **Objective.** Find a signal, visible while decoding, that separates "only A is right" from "only B is right".
- **Method.** Seven signals (confidence, margin, entropy, stability, divergence, disagreement, consecutive disagreement) over three windows, so 21 tests per task. AUC measures ranking quality: 0.5 is a coin toss, 1.0 is perfect. Exact permutation tests, corrected for 21 looks.
- **Results** [D]. Best-looking values were about .82 to .86, but the smallest corrected p-values were **.591** and **.606**. One entropy rule fixed one question per task and broke none.
- **Important context [I].** That rule scored 50/64 on GSM8K. Always using A would have scored 52/64.
- **Verdict.** No usable signal found.
- **Learnt.** An AUC of .86 means little with only 11 discordant questions and 21 tries.
- **Limits.** Very low power. This is absence of evidence. All signals were read on B's trajectory, which may favour B.
- **Led to.** E09, with new prompts and edits chosen without looking at A.

#### E09a. The intervention landscape (12-19 to 12-20)

- **Objective.** How often can *any* single edit rescue or ruin an answer? E02 looked only at disagreement states. E09 samples states using B alone, so agreement states are included.
- **Method.** GSM8K train 500–595 and 96 new HumanEval problems. One random state per quarter, one random target among B's four commits. Three edits: **delay** the token one step, **swap** it for B's next choice, or use a **random** other position. B finishes.
- **Jobs.** 503898 (pilot), 505633, 505751, 505808, 503907.
- **Results** [V]:

| Task | Edit | Fixes | Breaks | Net pp [95%] |
|---|---|---:|---:|---|
| GSM8K (383 states) | Delay | 11 | 5 | +1.56 [−0.78, 4.43] |
| | Swap | 13 | 6 | +1.82 [−0.78, 4.69] |
| | Random | 14 | 8 | +1.56 [−1.30, 4.43] |
| HumanEval (372 states) | Delay | 1 | 1 | −0.09 [−1.04, 0.78] |
| | Swap | 0 | 0 | 0 |
| | Random | 4 | 0 | +1.04 [0.26, 2.08] |

- Standalone scores: A 78 and B 72 on GSM8K. A 15 and B 20 on HumanEval.
- At least one edit rescued 12 of B's 24 GSM8K failures. At least one ruined 11 of its 72 successes.
- **A telling split** [V]. Among B's 24 GSM8K failures, edits rescued 12 of the 16 that A solved and **0 of the 8** that A also failed. None of these edits used A. So "A solves it" probably marks an *easier* question, not information that A must supply. Your test gave p = .00135, but it was post hoc and unadjusted. HumanEval did not repeat it (0/4 vs 4/72).
- **Verdict.** Rescue is often possible. A random edit does about as well as a deliberate one.
- **Caution.** The HumanEval random interval excludes zero but rests on 4 events. An exact test gives p = .125 [I].

#### E09b/c. Does A help predict which edits are useful? (12-20, CPU)

- **Objective.** The most direct test of "A's evidence is useful".
- **Method.** Ridge regression predicts whether a delay fixes, breaks or does nothing. Train on some prompts, test on others (four folds). Compare B's signals with B's plus A's.
- **Results** [J]. Lower error is better:

| Predictor | GSM8K held-out error |
|---|---:|
| Always predict "no change" | **.04167** |
| B's signals | .04467 |
| B's + A's signals | .04522 |

  Acting on positive predictions gave 8 fixes / 5 breaks with B's signals and 5 / 4 with A added. HumanEval had one fixed and one broken prompt, so no model was fitted.
- **Verdict.** Failed the pre-set rule. A's signals added nothing measurable, and neither model beat a constant guess.
- **Consequence.** E10 (a sequential controller) was not run.

#### E09d. Where do the fixes come from? (12-20, CPU)

- **Method.** Compare final texts of all E09 branches.
- **Results** [J for prompt sets, D for the rest]. 38 fixing events on math and 5 on code. The delayed slot ended with its **original token** in 27/38 and 4/5. All 43 changed something in later blocks. Seven math questions were rescued by all three edit types.
- **Learnt.** The fix often is not "a better token here". Changing *when* something is written changes what comes after.
- **Limits.** Retention also occurred in 9 of 19 math breaks, so it does not mark a good edit.
- **Led to.** E09e/f, a clean timing test.

#### E09e/f. Timing and ripple effects (12-20)

- **Objective.** Hold a token back for one step, then write back the **same** token. Does the answer still change?
- **Method.** Replays all 755 E09 states with B only. Main arm "forced" restores the original token along with four new ones. Controls: use the refreshed prediction, leave the position free, swap, or delay a different token.
- **Jobs.** 506050 (pilot), 506052, 506053, 506062, 506051.
- **Results** [V]:

| Comparison | GSM8K | HumanEval |
|---|---:|---:|
| **Forced restore vs untouched** | **11 / 4**, +1.82 pp [−0.52, 4.69] | **0 / 1**, −0.35 pp [−1.04, 0] |
| Refreshed token vs forced | 2 / 2 | 0 / 0 |
| Delay a different token vs untouched | 7 / 4 | 0 / 1 |

- In 329/383 and 314/372 cases the final canvas was identical anyway [D].
- One "break" is only formatting: 468.00 vs 468. Numeric matching would give 11/3 [D].
- **Verdict.** The process is sensitive to order. No reliable gain.
- **Learnt.** Diffusion decoding is path-dependent. A small timing change can alter later tokens even when the text at that slot is identical.

#### E09g. Does uncertainty tell good edits from bad? (12-20, CPU)

- **Results** [J]. After holding back a token, about 8% of nearby top predictions changed on both tasks (8.22% math; 8.07% code [D]). Entropy rose slightly (+.052 nats math; +.083 code [D]). Math fixes had a mean entropy change of −.184 and breaks +.172, but from 6 and 4 prompts, and the control target did not repeat the pattern.
- **Verdict.** No general rule. Models react alike on both tasks, but the reaction does not reveal whether the answer improves.

#### E09h. Fixed schedule on fresh tasks (12-20)

- **Objective.** Freeze one delay rule and test it on data not used to find it.
- **Method.** 90 MATH-500 problems with integer answers and all 90 MBPP validation problems. Always delay one token at step 4. Compare with no edit, a random time, and the most uncertain token.
- **Jobs.** 506129 (pilot), 506142, 506136.
- **Results** [V]:

| Task | Untouched | Fixed | Random time | Highest entropy | Fixed vs untouched |
|---|---:|---:|---:|---:|---|
| MATH-500 integers | 34 | 36 | 35 | 36 | 3 / 1, +2.22 pp [−2.22, 6.67] |
| MBPP | 15 | 15 | 15 | 15 | 1 / 1, 0 pp [−3.33, 3.33] |

- **Verdict.** Failed. All corrected p = 1.
- **Learnt.** The GSM8K pattern did not become a general rule. This was the right test to run: a promising pattern was checked on fresh data and dropped.

#### E09i. Block size and commits per step (12-20). *The clearest result of the phase*

- **Objective.** Is one delay more or less useful when the model writes more tokens at once?
- **Method.** B only, six settings, four arms each, 372 prompts: 96 GSM8K, 96 HumanEval, 90 MATH, 90 MBPP. 8,928 evaluations and 369,436 model calls [V].
- **Jobs.** 506144 (pilot), 506172, 506173, 506277, 506284, 506341, 506171.
- **Baseline accuracy** [V]:

| Task | N | 16/1 | 16/2 | 16/4 | 16/8 | 32/4 | 32/8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 96 | 86 | 81 | 72 | 46 | 75 | 54 |
| HumanEval | 96 | 46 | 31 | 20 | 6 | 18 | 7 |
| MATH-500 integers | 90 | 51 | 43 | 34 | 15 | 36 | 16 |
| MBPP | 90 | 39 | 33 | 15 | 2 | 16 | 2 |

- 16/8 vs 16/2 (the pre-planned comparison): −36.5, −26.0, −31.1 and −34.4 pp. All four intervals are far from zero [V].
- **16/2 vs 16/4, i.e. double the passes for one model [I]:**

| Task | Fixes / breaks | Net pp [95%] | Unadjusted p |
|---|---:|---|---:|
| GSM8K | 12 / 3 | +9.4 [1.0, 17.7] | .035 |
| HumanEval | 15 / 4 | +11.5 [3.1, 19.8] | .019 |
| MATH | 14 / 5 | +10.0 [1.1, 18.9] | .064 |
| MBPP | 19 / 1 | +20.0 [12.2, 30.0] | .00004 |

- Doubling block length at the same *k* gave no consistent gain. Every such interval includes zero [J].
- A single delay did not repair the loss from large *k*.
- **Verdict.** Strong and consistent on four tasks.
- **Learnt.** Refinement steps are valuable. **Any two-model method that costs twice the passes must be compared with one model given twice the passes.** That is a much harder baseline than the usual one.
- **Limits.** B only. Same prompts as E09 and E09h, so it is not independent of them. The mechanism is not identified.

**A direct budget comparison** (`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings/E17_identity.json` [J], recomputed [V]). Suppose you run A and B at 16/4 and have a *perfect* judge pick the right one. Compare with B alone at 16/2, which has the same nominal pass budget:

| Task | A or B right, perfect judge | B alone, same nominal budget | Fixes / breaks |
|---|---:|---:|---:|
| GSM8K | 88/96 | 81/96 | 9 / 2 |
| HumanEval | **24/96** | **31/96** | 8 / 15 |

On HumanEval, even a perfect chooser between two half-budget models scored below one full-budget model. That limit applies only to *choosing* between these two outputs. A method that builds a new answer could exceed it.

#### E10. Sequential correction. Not run

It required E09b/c to show a useful A+B signal. That failed.

#### E11. Does a temporary hint help, and must it be true? (12-20)

- **Objective.** Before building "model A sends B a message", test the best case. If even a *verified correct* hint does not help more than a *false* one, a real model's message is unlikely to.
- **Method.** B only. Put a note in the prompt for the first 1, 2, 4, 8 or all calls, then remove it. The note is **correct**, **incorrect** (one value changed) or **unrelated**. For GSM8K it is the first equation. For MBPP it is one example call with its result. Main test: note visible for four calls (one block).
- **Data.** 64 GSM8K train and 64 MBPP train. 2,048 runs.
- **Jobs.** 507707 (pilot), 507860, 507868, 507887, 507897, 507857.
- **Results** [V for counts, D for corrected p]:

| Task | Correct hint vs | Scores | Fixes / breaks | Corrected p |
|---|---|---:|---:|---:|
| GSM8K | No hint | 50 / 50 | 2 / 2 | 1 |
| | **False hint** | 50 / 50 | **0 / 0** | 1 |
| | Unrelated | 50 / 48 | 3 / 1 | 1 |
| | Hint kept throughout | 50 / 47 | 11 / 8 | 1 |
| MBPP | No hint | 17 / 11 | 8 / 2 | .563 |
| | **False hint** | 17 / 16 | **2 / 1** | 1 |
| | Unrelated | 17 / 19 | 6 / 8 | 1 |
| | Hint kept throughout | 17 / 21 | 4 / 8 | 1 |

- Seven of the eight MBPP fixes also happened with the false hint [V]. Seven of the eight had been syntax errors before the hint [D].
- **Verdict.** Failed.
- **Learnt.** Early context changes the trajectory (54 of 64 MBPP outputs changed later [D]). But the *truth* of the content barely mattered. On code the note probably acted as a formatting nudge.
- **Literature check.** Alongside E11 you reviewed related work on temporary prompts and model communication (`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings/E11-literature.md`).
- **Limits.** Hints came from reference answers, not a model, so **no cross-model transfer was tested**. Zero grade differences do not prove equivalence.
- **Companion check, `E11-arithmetic`** [D]. The first written arithmetic appears around call 26 (median, 53 of 64 outputs). So a hint removed after call 4 may vanish before it is needed. This motivated E12.

#### E12. Format or information? (12-20)

- **Objective.** (1) On code, give every arm a Python opening so format is fixed. Does a true result still help? (2) On math, show the hint exactly when the arithmetic is written.
- **Method.** MBPP: 64 new prompts, free or fixed opening × bare, call only, call + true result, call + false result. GSM8K: reuse E11's prompts and show the note during the block with the first operator. That uses hindsight.
- **Jobs.** 507959 (pilot), 507998, 508000, 507980.
- **Results** [V]:

| MBPP passing of 64 | Bare | Call only | True result | False result |
|---|---:|---:|---:|---:|
| Free opening | 12 | 9 | 13 | 13 |
| Fixed opening | 13 | 17 | **20** | **20** |

- True vs false result with fixed opening: 1 fix, 1 break. 51 of 64 outputs were token-for-token identical.
- GSM8K, 53 prompts with detectable arithmetic: baseline 40, and all four hinted versions 41.
- **Verdict.** Failed. The hint line of work was closed.
- **Learnt.** The same score for true and false content is the cleanest evidence that **a change in the output is not evidence that information was used**. Every ensemble claim needs a false-content control.

#### E13. Can A judge B's drafts better than B? (12-20)

- **Objective.** Change A's role from writer to *judge*. B writes several versions of one block. Does A pick a better one than B would?
- **Method.** B drafts a 16-token block at 4, 2, 1 and 8 commits per step. Each draft splits into a left half L and right half R. The judge hides one half and measures how well it predicts it from the other. In formula form, for model M:
  - `C[i,j]` = average of log p(R_j given L_i) and log p(L_i given R_j)
  - Subtract row and column averages ("centering"), so a half that is always easy to predict earns no credit
  - Choose the draft with the highest diagonal value
  - Needs at least three distinct left halves and three distinct right halves. Otherwise keep B's normal block
- **Data.** 96 GSM8K and 96 MBPP train prompts, unused before.
- **Jobs.** 508144 (pilot), 508484, 508524, 508586, 508390.
- **Results** [V]:

| Correct of 96 | B normal | A alone | A as judge | B as judge | **B, slower** | Oracle, eligible | Oracle, all drafts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 71 | 72 | 70 | 69 | **80** | 74 | 80 |
| MBPP | 17 | 15 | 17 | 17 | 17 | 17 | 20 |

- Only 34 of 192 prompts were eligible. A and B chose the same draft on 33 of them.
- "B, slower" spends similar compute on more careful decoding (8,763 calls against 8,530 for the judge on GSM8K [V]). It beat normal B by 11 fixes to 2 breaks (p = .022 unadjusted [I]). On MBPP it was 2/2.
- **Verdict.** Failed the opportunity rule. The judge was close to useless, and the same compute spent on B alone gained 9 math questions.
- **Learnt.** Same-family models have nearly the same taste. Also, B's own drafts rarely contained a rescue.
- **Led to.** Use a genuinely different family (Dream), and let it *supply* text.

#### E14. Text transfer between Dream and LLaDA (12-21)

- **Objective.** Does a 16-token block written by a different model family help the receiver finish?
- **Method.** Both models take turns as receiver. At token 16, 64 or 112, either the receiver itself (**self**) or the other model (**cross**) writes the next 16 tokens at 2 commits per step. The text is converted to the receiver's tokenizer, and the receiver finishes. **Cross vs self is the key comparison**, because it holds the extra drafting constant.
- **Data.** The same 96 + 96 prompts as E13. 2,688 graded outcomes.
- **Jobs.** 509754, 511335, 511365, 511401, 511519, 511053. **Excluded: 509430**, a duplicate first shard. It ran fully, but the end-of-job check crashed (`KeyError: 'grades'`) because the code had changed since submission. Its outputs matched the valid run [D].
- **Results** [V from `.logs/cf-dream-*.out`]:

| Task | Receiver | Start | Native | Self | Cross | Cross vs native | Cross vs self |
|---|---|---:|---:|---:|---:|---:|---|
| GSM8K | LLaDA | 16 | 71 | 71 | 73 | 12/10 | 12/10, +2.1 [−7.3, 11.5] |
| | | 64 | 71 | 77 | 77 | 10/4 | 6/6, 0.0 [−7.3, 7.3] |
| | | 112 | 71 | 74 | 69 | 4/6 | 4/9, −5.2 [−12.5, 2.1] |
| | Dream | 16 | 47 | 44 | 42 | 15/20 | 18/20, −2.1 [−14.6, 10.4] |
| | | 64 | 47 | 44 | 47 | 9/9 | 8/5, +3.1 [−4.2, 10.4] |
| | | 112 | 47 | 45 | 44 | 3/6 | 4/5, −1.0 [−7.3, 5.2] |
| MBPP | LLaDA | 16 | 17 | 18 | 16 | 5/6 | 6/8, −2.1 [−9.4, 5.2] |
| | | 64 | 17 | 18 | 16 | 2/3 | 2/4, −2.1 [−7.3, 3.1] |
| | | 112 | 17 | 15 | 14 | 0/3 | 0/1, −1.0 [−3.1, 0.0] |
| | Dream | 16 | 8 | 11 | 9 | 3/2 | 0/2, −2.1 [−5.2, 0.0] |
| | | 64 | 8 | 8 | 9 | 1/0 | 1/0, +1.0 [0.0, 3.1] |
| | | 112 | 8 | 8 | 8 | 0/0 | 0/0 |

- **Overall cross vs self:** GSM8K 52/55, −0.5 pp [−4.0, 3.0]. MBPP 9/15, −1.0 pp [−2.4, 0.3].
- LLaDA at 64 is the best-looking cell (71 → 77). But LLaDA's own draft also reached 77.
- **When does transfer help?** Post hoc, using grades unknown at decoding time [V counts, D intervals]:

| GSM8K case | Fixes / breaks | Net pp |
|---|---:|---|
| Receiver wrong, donor right | **22 / 8** | +9.7 [1.4, 18.1] |
| Receiver right, donor wrong | **8 / 16** | −5.6 [−11.8, 0.7] |
| Both right | 15 / 25 | −4.8 [−10.0, 0.5] |

  On MBPP the helpful case gave 0/1, so the pattern did not carry over.
- Union oracle: 83 math questions solved by either native run, 88 after adding self drafts, 91 after adding cross drafts [V]. Cross text reaches a few new solutions, but only with many runs and the answer key.
- **Verdict.** No dependable gain in either direction.
- **Learnt.** This is the most useful picture for the defense: **a partner is an asset when it is right and a liability when it is wrong**, and unconditional sharing averages the two away.
- **Limits.** Prompts reused from E13. Changed token length can shift block boundaries. The MBPP grader uses only two assertions. You re-graded with alternative rules and the conclusion held [D].

#### E15. Repeated feedback through hidden states (12-21 to 12-22). *The largest experiment*

**Where the idea came from.** On 12-21 you re-read all earlier evidence (`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings/E15-review.md`). E02 to E14 were all *single* interventions, and they cannot show what repeated cooperation does. Transplanting text or tokens had failed. So E15 sends a *reaction*: how Dream's understanding of the question shifts after reading what LLaDA has just written.

**How it works**

1. LLaDA-1.5 owns the only answer. Dream never writes into it.
2. After 16, 48, 80, … tokens, Dream reads the new text.
3. For each 16-byte piece of the question, measure how Dream's internal representation changed.
4. Subtract the part predictable from LLaDA's own change. What remains, the *residual*, is the message.
5. A small trained connector turns the message into a nudge on LLaDA's question representation at layer 24 of 32. The nudge is capped at a small fraction of each vector's size.
6. LLaDA continues, and the cycle repeats.

Both large models stay frozen. Only the connector is trained, on 192 synthetic problems, with 72 more for calibration and 48 held out. No benchmark data was used in training.

**Compute control.** Each prompt has one cap: LLaDA alone at 2 commits per step (128 calls for 256 tokens). Feedback arms pay for Dream's reads by giving up LLaDA steps (116 instead of 128). This is the only experiment in this phase designed with a shared compute cap from the start.

**Data.** 128 GSM8K, 128 MBPP and 128 IFEval prompts. 12 arms. 4,608 graded answers.

**CPU preparation** [D]. Text conversion was checked on E14's outputs: 9,651 of 9,673 reads succeeded, and all 22 failures were code outputs exceeding capacity. All 384 prompts fit under both tokenizers.

**Jobs, all exit 0** [V]

| Job | Role | Content |
|---|---|---|
| 511813 | Training | Connector and four variants, 1,056 s |
| 511814 | Evaluation shard 0 | Prompts 0–3 per task |
| 513000 | Shard 1 | 4–34 |
| 513006 | Shard 2 | 35–65 |
| 513080 | Shard 3 | 66–96 |
| 511815 | Shard 4 | 97–127 |

These **are** written up, in `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/findings/E15.md` (12-22, 11:35). I recomputed every score from the five `.out` files and all match.

**Main result** [V]:

| Task | Compared with | Live / reference | Fixes / breaks | Net pp [95%] | Live / reference cost |
|---|---|---:|---:|---|---:|
| GSM8K | LLaDA | 110 / 111 | 6 / 7 | −0.78 [−6.25, 4.69] | 0.99 |
| | Dream | 110 / 100 | 20 / 10 | +7.81 [−0.78, 16.41] | 1.23 |
| MBPP | LLaDA | 31 / 33 | 9 / 11 | −1.56 [−8.59, 5.47] | 1.04 |
| | Dream | 31 / 41 | 12 / 22 | −7.81 [−17.19, 0.78] | 2.00 |
| IFEval | LLaDA | 67 / 70 | 10 / 13 | −2.34 [−9.38, 4.69] | 1.02 |
| | Dream | 67 / 57 | 27 / 17 | +7.81 [−2.34, 17.19] | 1.12 |

**All arms** [V]. The pooled column is my sum over the 384 prompts:

| Arm | What it tests | GSM8K | MBPP | IFEval | Pooled |
|---|---|---:|---:|---:|---:|
| llada | LLaDA alone, full cap | 111 | 33 | 70 | **214** |
| held | First message kept for the whole answer | 111 | 31 | 69 | 211 |
| raw | Dream's change without the subtraction | 110 | 32 | 67 | 209 |
| static | Fixed message from the question only | 108 | 33 | 68 | 209 |
| **live** | **The proposed method** | 110 | 31 | 67 | **208** |
| shuffled | Message from an unrelated problem | 106 | 33 | 69 | 208 |
| placebo | Connector trained on wrong messages | 111 | 33 | 62 | 206 |
| late | Only one late message | 105 | 32 | 66 | 203 |
| null | Same schedule, no message | 106 | 32 | 64 | 202 |
| wrong | Dream's reaction to a different draft | 109 | 29 | 64 | 202 |
| early | Only the first message | 109 | 29 | 63 | 201 |
| dream | Dream alone, full cap | 100 | 41 | 57 | 198 |

**Where the loss comes from [I, exact arithmetic on the counts]**

| Step | Fixes / breaks | Net | p |
|---|---:|---:|---:|
| Give up LLaDA steps to pay for Dream (null vs llada) | 25 / 37 | −12 | .16 |
| Add the message (live vs null) | 11 / 5 | +6 | .21 |
| **Total (live vs llada)** | 25 / 31 | **−6** | .50 |
| Real message vs unrelated message (live vs shuffled) | 14 / 14 | **0** | 1.0 |

The message may recover part of what it cost, but not all, and an unrelated message did equally well. None of these differences is statistically reliable.

**What training showed** [V from `fit.jsonl`]. Held-out next-token loss, lower is better. "No message" = 2.507:

| Variant | Own message | Mismatched message | Beats "no message" on |
|---|---:|---:|---:|
| live (residual) | 2.516 | **2.494** | 19 of 48 |
| raw | **2.386** | 2.544 | 45 of 48 |
| static | 2.395 | 2.534 | 40 of 48 |
| placebo | 2.490 | 2.499 | 33 of 48 |

- The live connector was already **no better than silence before the benchmark run**. The subtraction step seems to have removed the useful part.
- Unsubtracted Dream changes did help on synthetic data, and there the right content beat mismatched content. That did not become a benchmark gain (raw 209 vs LLaDA 214).
- Calibration learned nothing: all 72 live trials ended in ties.
- The nudge was very small. The docs state a 2% cap, but with calibration at zero the code (`Bridge.forward` and `apply_write` in `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/decoding/response.py`) scales it to **at most about 1%** [I].

**Verdict.** Failed the pre-set screen: no task family beat both standalones.

**Learnt**
- Feedback did reach the model. 187 of 384 answers changed relative to no message (48, 59, 80 [V]). Changing text is easy. Improving it is not.
- Repeating the message did not beat sending it once (held 211, live 208).
- Do not run the benchmark until the training signal beats "no message" and "wrong message".

**Limits**
- With 128 prompts per task, gains up to about +5 pp over LLaDA are still inside the intervals. This shows no detected gain, not zero effect.
- Equal compute was **planned, not achieved**, because runs stop early at different points. The report flags all three tasks as outside the 1% tolerance [J]. Do not say "at equal compute".
- One connector design, one direction, tiny synthetic training set of three template families.
- Dream was the stronger model on MBPP (41 vs 33) but could only advise.

#### E16. When could joint evidence change a decision? (12-21, theory and CPU)

- **Idea.** When a model fills four blanks at once, it picks each without seeing the other three. A second model could say how much token *j* should change once the others are visible.
- **The bound.** For one position with top probability p_j and runner-up q_j, a hidden dependence can overturn the choice only if
  `p_j − q_j < sum of (1 − p_i) over the other positions`.
  In words: the gap must be smaller than the total doubt in the other tokens.
- **Results** on saved E09 states [J]. 31.9% of GSM8K groups and 28.2% of HumanEval groups were "open". 68.2% of open groups had **A and B in full agreement**, so waiting for disagreement misses most candidates [D]. The top choice actually changed in 47 of 203 open and 3 of 552 closed cases.
- A much simpler rule, "smallest margin first", caught 49 of 50 changes against 47 of 50 for the bound.
- **Verdict.** Correct mathematics, no practical advantage over margins. The proposed cross-model method was **never run**.
- **Limit.** Every reveal here was B's own. Nothing about a second model was measured.

#### E17. One shared outcome, two private histories (12-21, theory and CPU)

- **Idea.** Do not force the models to agree on wording. Let each reason in its own way and couple them only through the *final answer*. The ideal answer distribution is the normalized geometric mean, `q(z) ∝ sqrt(p_A(z) · p_B(z))`.
- **Agreement audit on saved greedy runs** [J]:

| Pair | N | Identical full text | Same extracted answer | Of those, both right |
|---|---:|---:|---:|---:|
| Two LLaDAs, GSM8K | 1,319 | 32 | 850 | 771 (90.7%) |
| LLaDA + Dream, GSM8K | 1,319 | **0** | 667 | 644 (96.6%) |
| LLaDA + Dream, HumanEval | 164 | 0 | 0 | — |
| LLaDA + Dream, MBPP | 500 | 0 | 0 | — |

  **Good for the thesis:** when LLaDA and Dream gave the same number, it was right 96.6% of the time. They never wrote the same text. This compares selected subsets of saved runs, so it is not an ensemble score.
- **Fusion damaged answers both models already had right** [J, percentages mine]. Among questions both models solved alone:

| Fusion run | Both right alone | Fusion got wrong |
|---|---:|---:|
| Two LLaDAs, GSM8K | 771 | 70 (9.1%) |
| LLaDA + Dream, LLaDA canvas (446637) | 644 | 151 (23.4%) |
| LLaDA + Dream, Dream canvas (446636) | 644 | 119 (18.5%) |

  This is direct evidence about TSE. The models agreed on the *answer* but not on the *wording*, and mixing them word by word can break both solutions. It is the strongest reason to look at agreement at the answer level.
- **The key mathematical result.** The exact coupled process gives the same probabilities as "choose the answer from the pooled distribution first, then let each model write its own path to it". So the exact target **does not by itself show any benefit from talking during decoding**.
- **Toy test.** 600 synthetic cases. When the two models had *opposite* error patterns, pooling helped in all six groups (for example 57.2% → 75.6% on addition at noise .25). With *identical* errors it lost slightly (57.2% → 54.0%) [D].
- **Learnt.** Ensembles help when errors differ. That is standard theory, shown exactly here. With greedy decoding and different answers, the formula has no solution at all.
- **Verdict.** Kept as a reference. No neural run.
- **Comparison with TIE** (arXiv 2606.16281, the closest published method). TIE copies the leading model's partial answer into the others. E17 lets each keep its own. You did not re-run TIE in this phase.

#### E18. Is there enough overlap for E17 on real outputs? (12-21, CPU)

- **Method.** For each E14 prompt, take four paths per model (native and three self drafts). Ask how often the models share an answer, and how often that would repair a mistake. Rule: at least five repairs per model on both tasks.
- **Results** [J]:

| Answer format | Any shared answer | Shared and correct | Repairs for LLaDA / Dream |
|---|---:|---:|---:|
| GSM8K number | 61 of 96 | 59 | 8 / 16 |
| MBPP syntax tree | 4 of 96 | 3 | **0 / 0** |

- With LLaDA as fallback, GSM8K would reach 79 vs 71 for LLaDA alone (8 fixes, 0 breaks, +8.3 pp [3.1, 14.6]). That used eight full paths, roughly **7.5 times** LLaDA's passes, and reused development prompts. It is not a fair comparison.
- Even a perfect program matcher could add at most 3 successes for LLaDA and 2 for Dream on code.
- **Verdict.** Math passed, code failed, so work stopped.
- **Learnt.** Agreement is a strong filter for short numeric answers. It does not work for code, where correct programs are written in many ways.

---

### P5.6 What worked

1. **A clean causal method.** Same canvas, one change, same model finishes. Every graded comparison has a self, random, false-content or no-message control.
2. **E09i, a strong general finding.** Fewer commits per step improved accuracy on four tasks out of four.
3. **Evidence of complementarity.** E07, E09 and E14 all show each model solving questions the other misses.
4. **A clear description of when transfer helps** (E14, math): donor right and receiver wrong, 22 fixes to 8 breaks. Post hoc.
5. **High precision of cross-family agreement** (E17): 96.6% correct when LLaDA and Dream give the same GSM8K number.
6. **Working cross-tokenizer tools.** 926 verified text insertions in E14 [D] and three full tasks of hidden-state feedback in E15.
7. **Research discipline.** Rules written in advance, failures reported, pilots kept without tuning, regrading, file hashes.

### P5.7 What did not work

| Way of using the second model | Experiment | Outcome |
|---|---|---|
| Its choice of position or token | E02 | Same as the model's own alternative |
| Its confidence signals, to choose a model or an edit | E08, E09b/c | No usable signal |
| A message in the prompt (best case, from the answer key) | E11, E12 | False content worked equally well |
| Judging the first model's drafts | E13 | Same choice 33 of 34 times |
| Writing a block of text | E14 | Helps and hurts equally |
| Repeated hidden-state feedback | E15 | Below LLaDA alone, equal to an unrelated message |
| Fixed timing rules with no second model | E09h | Did not generalize |

### P5.8 Overall conclusion: when does one model's evidence help another?

**It helps when all of these hold:**
1. The partner is right where the receiver is wrong.
2. The receiver has not yet locked in the mistake.
3. The partner offers something the receiver would not have reached by itself.
4. The gain exceeds what the same compute would buy on one model.

**Condition 1** holds on some questions, but cannot be recognised during decoding with the signals tried. **Condition 3** mostly failed for the two LLaDAs, which are too similar. **Condition 4** failed in E13 and E15.

**What this implies for fusing distributions (TSE)**

- Averaging at every step applies the partner's influence *everywhere*, including where the partner is wrong. E14's near-cancelling fixes and breaks look like the 120/122 split of full averaging. This is an analogy, not a proof, because E14 transfers text and TSE averages probabilities [I].
- For same-family models, most disagreement concerns order, so averaging mainly reshuffles the order. Order changes move answers in both directions.
- Your audit of earlier fusion runs (E15-review [J]) shows results depend on the task. Contrasts are against the stronger single model, choosing the better fusion direction **after** seeing results, with unadjusted p:

| Task | N | LLaDA / Dream | Best fusion | Fixes / breaks | Net pp | p |
|---|---:|---:|---:|---:|---:|---:|
| MATH500, Math-Verify grading | 500 | 99 / 114 | 162 | 87 / 39 | **+9.6** | .00002 |
| MATH500, corrected exact match | 500 | 80 / 104 | 125 | 80 / 59 | +4.2 | .089 |
| HumanEval | 164 | 30 / 44 | 59 | 24 / 9 | +9.2 | .014 |
| HumanEval, LLaDA early stop suppressed | 164 | 56 / 44 | 55 | 13 / 14 | −0.6 | 1 |
| GSM8K | 1,319 | 893 / 827 | 872 | 189 / 210 | −1.6 | .32 |
| MBPP | 500 | 137 / 229 | 187 | 39 / 81 | **−8.4** | .0002 |

  - **MATH500 is the best positive evidence for TSE.** It still needs a compute-matched single model. In E09i, doubling one model's steps gained +10 pp on integer MATH problems. The model, prompts and settings differ, so this is a warning, not a refutation [I].
  - A separate 768-question GSM8K check of position fusion scored 551, against 575 and 560 for the single models (103/127, −3.1 pp [−6.9, 0.8]) [J].
  - **HumanEval's gain disappears** once LLaDA's early stopping is fixed. It was largely a stopping artefact.

**One-sentence version to say aloud:** *"Two diffusion models carry complementary skill, but fusing them blindly passes on their mistakes as readily as their insights. What is missing is not a better averaging formula but a way to know when to listen, tested against a single model with the same compute."*

---

### P5.9 Discrepancies, uncertainties and cautions

**Raw data vs docs.** I recomputed the headline counts for E02, E07, E09a, E09e/f, E09h, E09i, E11, E12, E13, E14 and E15. **I found no mismatch in fixes, breaks or scores.** Small differences in interval ends come from random resampling.

**Not recomputed.** E08's AUCs and permutation tests, corrected p-values in E11 and E12, E09d's text-change counts, E17's toy table and the E14 regrading checks. I read them in the docs or saved JSON.

**Points to fix or handle with care**

1. **`/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/research/STATUS.md` reads ambiguously.** Its "Current question" still reads as open, while the next line records that E15 failed.
2. **"2% cap" in E15.** The code gives about 1% in the actual run [I]. Confirm before stating a number.
3. **"Equal compute" must not be claimed for E15.**
4. **Intervals and tests can disagree when events are few.** Examples: E09 random on HumanEval (4/0), E11 MBPP vs no hint (8/2), E12 call vs bare (4/0). Each interval excludes zero, but the test is not significant. Quote the test.
5. **Zero-width intervals** (E11, E13, E14) mean no grade changed, not that arms are equivalent.
6. **Prompt reuse.** These are not independent replications:
   - E02 → E07, E08
   - E09 → E09d, e, f, g, i, E16, E17 budget check
   - E09h → E09i
   - E11 GSM8K → E12 timing
   - E13 → E14 → E15 transport check, E18
7. **Graders are local.** HumanEval uses a restricted sandbox, and some MBPP runs use two assertions. Do not compare these scores with published ones. B's HumanEval 20/96 at 16/4 is low.
8. **Grader sensitivity on math.** With last-number matching, E14 cross vs self moves from 52/55 to 35/51 [D]. The conclusion holds, the numbers do not.
9. **Exit code 0 does not mean valid.** Jobs 497861 and 509430 both show exit 0 with state "invalid".
10. **E02 shard 0** (job 497508) lacks a manifest and source version. Its rows are valid.
11. **Greedy decoding only.** No random seeds were varied, so nothing is known about sampling variability.
12. **Citations.** The plans cite dozens of recent preprints. I checked two on arXiv, and both exist with matching titles: TIE (2606.16281) and Hidden Messages Between Diffusion Language Model Agents (2610.28905). **You should verify every other citation before using it.** The second paper matters for E15: its abstract reports that swapping messages sharply changes the receiver, and that one late transfer beat four repeated exchanges. E15 found no content effect, so the committee may ask why the two differ.
13. **"Fixed in advance" rests on file dates, not commits.** Nothing was committed at the time, so there is no tamper-proof record. File dates support the claim for E02, E09a, E09e/f, E09h, E09i, E11, E12, E13 and E15: the plan was last modified before the first run. They cannot support it for **E14**: `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/plan/transfer.md` was last modified on 12-21 at 17:57, after the runs finished at 16:53.
14. **My intervals for 16/2 vs 16/4** move by about 1 pp between resampling runs. Quote them rounded.

**Could not determine**
- Why job 497861 was cancelled, by you or by a time limit. The log only shows a termination signal during slow loading.
- Whether GSM8K or MBPP training items were in the models' training data.
- Whether a better-trained E15 connector, or Dream as receiver, would have worked. Neither was tried.

---

## Phase 6. Looking for the signal that says when to listen (24 to 29 December)

**Where the work lives.** `/home/juan.guevara/naruto/dllm-linear-probe` (branch `dllm-linear-probe`) and `/home/juan.guevara/naruto/dllm-crosscheck` (branch `crosscheck-ensemble`). All of it was committed on 29 December.

Section P6.2, the evidence review, and section P6.4, the MATH500 baseline, corrected earlier claims along the way.

**The question.** Phase 5 showed that a partner helps when it is right and you are wrong, and hurts in the mirrored case. So the missing piece is a signal that tells the two cases apart. Phase 6 tried four places to find it:

| Step | Where the signal might be | Outcome |
|---|---|---|
| 6.1 Linear probe | Inside the hidden states of both models | No demonstrated complementarity |
| 6.3 Crosscheck | In how well each model reconstructs an answer | Failed its fixed gate on all four tasks |
| 6.5 Referee | In whether a third run repeats an answer | Works, but fusion is not needed for it |
| 6.6 Voting test | In agreement between two model families | Voting works. The second model adds nothing here |
| 6.7 Conversion test | In whether a draft changes the other model's mind | Queued, no result yet |

---

### P6.1 Linear probe: do the two models hold different information? (24 to 28 December)

- **Objective.** Before building more communication between models, check whether their internal states contain different information about the same question. If a classifier reading both models beats a classifier reading the better one, there is something to combine.
- **Why this design.** It follows Kudo et al. on multi-step arithmetic, using their generator at a pinned commit (`/home/juan.guevara/naruto/faithful-cot-multistep-arithmetic`, `426e9aa`). The task has a known hidden quantity: in `a = 1 + b, b = 2 + c, c = 1 + 2`, the middle value is 5. Dream and LLaDA split the solution into the same 67 token pieces, so the same position means the same thing in both.
- **Method.** Reveal the first 0, 25, 26 or 45 tokens of the reference solution. Read the hidden state at the position of the middle digit. Train a ten-class linear classifier to predict the digit. 1,000 training and 200 test questions.

**Jobs and results** [V for the final scores in `summary.json`, D for the rest]

| Job | What | Result |
|---|---|---|
| 519481, 519483 | Pilot. Same settings, matching outputs, so count it once | The trained probes were badly under-trained. LLaDA's own digit ranking was already right on 71% with nothing revealed and 100% from 25 tokens on |
| 525414 | Fit every layer properly, nothing revealed | Dream best at layer 24: 73.5%. LLaDA best at layer 32: 89% |
| 527796 | All 896 layer pairs | Hit its time limit at 864 of 896 pairs. Replaced by the next job |
| 527185 | All pairs, with selection on validation data | **Joint 90.5% against 89.0% for LLaDA alone. 11 fixes, 8 breaks, p = .65, 95% interval −3 to +6 points** |

**The four figures**

| Figure | What it shows | How to read it |
|---|---|---|
| [prefix-0-dream.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/525414/prefix-0-dream.png) | Probe quality for each of Dream's 28 layers | The digit becomes readable in the middle layers, peaks near layers 24 to 25, then fades |
| [prefix-0-llada.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/525414/prefix-0-llada.png) | The same for LLaDA's 32 layers | The digit is hardly readable until the last three layers, then jumps |
| [raw.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/527185/raw.png) | Heatmap over all layer pairs, raw features | Only the column with LLaDA's last layer comes close to the best single layer |
| [standardized.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/527185/standardized.png) | The same with standardized features | The gain over the best single layer is near zero or negative almost everywhere |

- **Learnt.** The two families store the same fact at different depths. That is interesting on its own. But reading both did not reliably beat reading LLaDA alone.
- **Limits.** 200 test questions that had been looked at before. The task is too easy once a few tokens are visible, because LLaDA is then at 100%. A probe shows that information can be read out. It does not show that the model uses it.
- **One hint, not a result.** Among raw features the joint classifier also had a better loss than LLaDA alone (.312 against .381) [V]. It was not the pair fixed for the final test.
- **Verdict.** No demonstrated complementarity. This line was paused.
- **Show it?** Backup only. The two per-layer plots make a good "where does each model know the answer" slide if someone asks about representations.

### P6.2 The evidence review of 27 December

You re-read all saved ensemble runs side by side. This was the turning point of the phase, because it found three problems with the headline results:

1. The HumanEval gain mostly disappears when LLaDA's early stop is prevented.
2. The best GSM8K fusion runs had no matching single-model baseline in the logs. The baselines were later found in W&B, and both models beat fusion.
3. A possible end-token defect in the projection. This report confirms it from the saved projection tables (Part 1, Finding 5).

It also measured the room for improvement. A perfect chooser between the two models would score 81.6 against 67.7 on GSM8K, 35.8 against 22.8 on MATH500, 51.6 against 45.8 on MBPP and 41.5 against 34.2 on HumanEval.

### P6.3 Crosscheck: can the models judge finished answers together? (27 to 28 December)

- **Objective.** Build an ensemble in which both models decide which parts of a draft to keep. That needs a joint score that tracks correctness. Stage 1 tests only the score.
- **Method.** Take the saved LLaDA and Dream answers. Hide a group of tokens, ask each model how likely the hidden tokens are, and repeat for all groups. Do it again without the question. The difference is the `contrast` score: how much does knowing the question help explain this answer? The score with the question alone is `raw`.
- **Rule fixed before any real score.** On at least two tasks, the two-judge contrast score must pick the right answer more often than always trusting the stronger model, and it must rank better than either judge alone and better than answer length.
- **Jobs.** Pilot 529993 (its Dream scores are invalid, wrong end marker, found and fixed). Full run **531938**: 2,483 questions in 196 minutes.

| Task | Contrast, both judges (AUC) | Raw score, both judges: picks right | Always trust the stronger model |
|---|---:|---:|---:|
| GSM8K | .477 | 909 | 934 |
| MATH500 | .433 | 111 | 114 |
| MBPP | .404 | 239 | 229 |
| HumanEval | .479 | 52 | 56 |

An AUC of .5 is a coin toss. All four contrast scores are below it.

- **Verdict.** Failed on all four tasks. The repair stage was not built.
- **Learnt.** Subtracting the no-question score removed what little signal existed. The two judges mostly agree with each other (their margins correlate .62 to .86), so the second judge adds little. On MBPP, Dream judging alone reached 240 against 229, but that was found afterwards and is not corrected for the many comparisons.
- **A side finding that changed the MATH500 story.** Dream's saved zero-shot MATH500 answers are under 40 characters on 444 of 500 questions, with a median of 2, although the prompt asks for reasoning. So the MATH500 gain compared worked solutions with bare answers.

### P6.4 The MATH500 baseline, done properly (28 to 29 December)

- **Objective.** Get a Dream baseline that reasons before claiming a gain.
- **Method.** Give both models the same five worked examples. Decoding as before: 512 tokens, 256 steps, one block.

| Job | Model | Math-Verify, zero examples | Math-Verify, five examples |
|---|---|---:|---:|
| 535533 | Dream | 114 | **164** (+79 / −29) |
| 535534 | LLaDA | 99 | 108 |
| 452344 | Fusion, LLaDA-led | **162** | not run |

- **Learnt.** Dream alone with five examples (164) equals zero-shot fusion (162): 58 fixes, 56 breaks, p = .93. The gain over the *stronger* model on MATH500 therefore does not survive a reasoning baseline. The prompts differ, so the fair test is fusion with the same five examples. That has not been run.
- **What does survive.** Fusion still beats LLaDA on the 435 questions where LLaDA wrote at least 300 characters: 122 against 91, +59 / −28, p = .0012. That split was chosen afterwards.
- **Possible reason for the low scores.** One 512-token block is a weak way to decode. On GSM8K the same choice cost LLaDA 208 questions (744 against 952 with the same prompt, numeric match).

### P6.5 Referee: let fusion settle disputes instead of writing answers (28 December)

- **Idea.** When LLaDA and Dream give the same GSM8K answer they are right on 675 of 700. Fusion can only lose there, and it did: LLaDA-led fusion broke 144 of those 675. So keep agreed answers, and ask fusion only about disputes.
- **Rule.** Both models answer alone. If they agree, stop. If not, run fusion. If fusion repeats one of the two answers, take that answer. If it says something new, keep the stronger model's answer.
- **Test.** A replay on saved answers. No new generation. [V: I reproduced the table]

| Task (base model) | Fusion | Fusion writes every answer | Fusion as referee |
|---|---|---:|---:|
| GSM8K (LLaDA, 934 of 1,319) | LLaDA-led | 867, +176 / −243 | **1,019, +96 / −11** |
| | Dream-led | 887, +167 / −214 | **1,021, +96 / −9** |
| MATH500 (Dream zero-shot, 114 of 500) | LLaDA-led | 162, +87 / −39 | 143, +43 / −14 |
| | Dream-led | 128, +71 / −57 | 128, +20 / −6 |
| MBPP (Dream, 229 of 500) | LLaDA-led | 141, +33 / −121 | 235, +11 / −5 |
| | Dream-led | 187, +39 / −81 | 236, +13 / −6 |
| HumanEval (LLaDA with stop fix, 56 of 164) | LLaDA-led | 59, +18 / −15 | 62, +9 / −3 |
| | Dream-led | 52, +16 / −20 | 59, +7 / −4 |

- **What worked.** The referee role has more fixes than breaks in all eight comparisons, four of them at p < .05. The same fused outputs that hurt as an author help as a referee.
- **What undercuts it.** A plain second LLaDA run is an equally good referee: 1,023 against 1,019. So the gain comes from asking a third time, not from fusion.
- **Limits.** The rule was chosen after seeing these questions. The base model was chosen by its score. GSM8K needs about 188 passes per question.
- **Longer chain.** LLaDA, Dream, LLaDA rerun, then both fusions, stopping at the first repeat, reached 80.0% by the harness score at 198.5 passes. This was also picked afterwards.
- **Second data set.** On 768 GSM8K training questions at 128 steps (job 431372), LLaDA had 581, Dream 562, and the referee rule 642 (+74 / −13). This also had no same-model voting control.
- **An 800-question confirmation** with frozen question IDs was prepared. It was dropped after the voting test below answered the main question.

### P6.6 The voting test: is the second model needed? (28 to 29 December)

This is the best-designed experiment of the thesis, and its result is negative.

- **Question.** Does a vote that mixes LLaDA and Dream beat a vote of LLaDA with itself, at the same number of runs?
- **Method.** Four prompts that differ only in which worked examples they show. Run the models in a fixed order, stop when an answer repeats, otherwise keep the first answer. LLaDA-only uses LLaDA on all four prompts. Mixed swaps in Dream on prompts 2 and 4.
- **Rule fixed on 28 December, before any run.** Mixed must beat LLaDA-only at p < .05, and the average gain over all 24 prompt orders must have a 95% interval above zero.
- **Jobs.** 535588 (LLaDA) and 535589 (Dream). Prompt 1 reproduced the November runs word for word on all 1,319 questions. [V: I recomputed every count]

| | Correct of 1,319 | Against LLaDA prompt 1 (934) |
|---|---:|---|
| LLaDA, four single runs | 934, 907, 922, 937 | |
| Dream, four single runs | 827, 821, 815, 818 | |
| **LLaDA voting with itself** | **1,057** | +145 / −22 |
| **LLaDA and Dream voting** | **1,054** | +139 / −19 |
| Dream voting with itself | 924 | |

Mixed against LLaDA-only: **+55 / −58, p = .85**. Averaged over all orders: −0.33 points, interval −1.31 to +0.71.

![Voting on GSM8K](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/voting_gsm8k.png)

- **Verdict.** The rule failed on both parts. At this setting, the gain comes from voting and not from having a second model.
- **Learnt.** Dream brings different errors, but it is also 8 points weaker here. A possible reading is that the two effects cancel. It has not been tested where the models are equally strong. Note that at the 256-step setting Dream is the *stronger* model (82.6 against 78.2), so the answer may differ there.

### P6.7 The conversion test: running next (28 December, queued)

- **Idea.** Agreement treats every disputed answer alike. A stronger test: take one model's draft, hide its final answer and half of its other tokens, and let the *other* model fill the gaps. If the other model now abandons its own answer and arrives at the draft's answer, the draft has "converted" it. A draft that convinces a sceptic is better evidence than a draft that is merely confident.
- **Rule.** If exactly one draft converts the other model, take its answer. If both or neither do, run LLaDA once more as a tie-break.
- **Controls fixed in advance.**

| Control | What it rules out |
|---|---|
| LLaDA, Dream and up to two reruns: **1,063 at 171 passes** | "Any extra runs would do the same" |
| The same policy, but each model refills *its own* draft | "The second model adds nothing" |

Both must be beaten at p < .05 with at most 10% more passes.

- **Jobs.** 537560 (GSM8K), 538200 (MATH500), 538201 (MBPP), 538202 (HumanEval). When this report was written, on 29 December, all four were pending, with an estimated start on 31 December at 04:32. **There is no result to present.**
- **Why it matters for the defense.** It is the direct answer to "what are you doing to fix it". It uses the second model for something that a single model cannot do for itself, and it includes the control that would prove or disprove that.
- **Be careful.** If it passes, it still needs confirmation on the 800 unused questions, because the GSM8K test questions have been inspected many times.

### P6.8 What Phase 6 established

1. **Judging by likelihood does not work here.** Three separate attempts failed: draft judging in Phase 5 (E13), the token-damage and likelihood tie-breaks tried for the referee, and the crosscheck gate.
2. **Agreement between complete answers does work**, on tasks with short comparable answers.
3. **The same-model control is decisive.** Without it you would have reported a gain of 120 questions for a two-model ensemble. With it, the two-model part of that gain is zero.

---

# Part 5. Results by benchmark

This part puts the main full-size runs from all phases side by side. Smaller runs and pilots are in the chapters. **Compare rows only inside one block of a table.** A different setting is a different experiment.

## 5.1 GSM8K, all 1,319 questions, harness score

| Setting | Arm | Correct | % | Section |
|---|---|---:|---:|---|
| **LLaDA only.** 5 examples, 256 tokens, 64 steps, block 64 | Native decoding | 909 | 68.9 | P1.1 |
| | Attention proposals with lookahead, best of the first design | 939 | 71.2 | P1.8 |
| | Three rules, unanimous vote (128 passes) | 959 | 72.7 | P1.11 |
| | Corrected seed, most confident (about 144 passes, estimated) | 1,036 | 78.5 | P1.10 |
| **Same model twice.** 5 examples, 512 tokens, 128 steps, block 32 | LLaDA, best of three controls | 899 | 68.2 | P2.2 |
| | LLaDA at two temperatures, fused | 920 and 913 | 69.8 and 69.2 | P2.2 |
| **LLaDA + Dream.** 5 examples, 256 tokens, 64 steps, block 16 | LLaDA | **893** | **67.7** | P3.4 |
| | Dream | 827 | 62.7 | P3.4 |
| | CTCA, Dream-led | 872 | 66.1 | P3.4 |
| | CTCA, LLaDA-led | 833 | 63.2 | P3.4 |
| | CTCA union | 816 | 61.9 | P3.4 |
| | CTCA, LLaDA-led, entropy gate | 815 | 61.8 | P3.4 |
| | CTCA, LLaDA-led, commit when stable for three steps | 754 | 57.2 | P3.4 |
| **LLaDA + Dream.** No examples, 256 tokens, 256 steps, block 16 | Dream [W] | **1,089** | **82.6** | P3.4 |
| | TIE, run in your setup [W] | 1,043 and 1,042 | 79.1 and 79.0 | P3.4 |
| | LLaDA [W] | 1,032 | 78.2 | P3.4 |
| | CTCA, LLaDA-led | 1,009 | 76.5 | P3.4 |
| | CTCA, Dream-led | 997 | 75.6 | P3.4 |
| **Same, but one 256-token block** | CTCA, Dream-led | 868 | 65.8 | P3.4 |
| | CTCA, LLaDA-led | 860 | 65.2 | P3.4 |
| **LLaDA + LLaDA-1.5.** No examples, 256 tokens, 64 steps, one block | LLaDA | 720 | 54.6 | P4.4 |
| | LLaDA-1.5 | 705 | 53.4 | P4.4 |
| | Fusion | 736 | 55.8 | P4.4 |
| **LLaDA + LLaDA-1.5.** Same, block 16 | LLaDA | 909 | 68.9 | P4.4 |
| | LLaDA-1.5 | **933** | **70.7** | P4.4 |
| | Fusion | 931 | 70.6 | P4.4 |

The number 909 appears twice by coincidence. They are different runs.

## 5.2 GSM8K, numeric match, the voting test

| Arm | Correct of 1,319 |
|---|---:|
| LLaDA, one run | 934 |
| Dream, one run | 827 |
| **LLaDA voting with itself** | **1,057** |
| **LLaDA and Dream voting** | **1,054** |
| Dream voting with itself | 924 |

## 5.3 HumanEval, all 164 problems, 768 tokens, 384 steps, one block

| Arm | Early stop not fixed | Early stop fixed |
|---|---:|---:|
| LLaDA | 30 | **56** |
| Dream | 44 | not run |
| CTCA, LLaDA-led | **59** | 55 |
| CTCA, Dream-led | 52 | not run |

The Dream column gap is a fair question. 52 of Dream's 164 answers are also under 50 characters. A Dream run with the same fix would complete the table.

## 5.4 MATH500, 512 tokens, 256 steps, one block

| Arm | Original grader | Corrected exact match | Math-Verify |
|---|---:|---:|---:|
| LLaDA, no examples | 77 | 80 | 99 |
| Dream, no examples | 96 | 104 | 114 |
| CTCA, LLaDA-led, no examples | 120 | 125 | **162** |
| CTCA, Dream-led, no examples | 73 | 94 | 126 |
| LLaDA, five examples | | 105 | 108 |
| Dream, five examples | | | **164** |
| CTCA, five examples | | | **not run** |

The report's "+4.2 points" is 125 against 104. Its "+9.6" is 162 against 114.

## 5.5 MBPP, all 500 problems, three examples, 512 tokens, 256 steps

| Arm | Passed |
|---|---:|
| Dream | **229** |
| LLaDA | 137 |
| CTCA, Dream-led | 187 |
| CTCA, LLaDA-led | 141 |

Here one model is much weaker. Equal weights let it drag the stronger one down. This is the clearest argument for weights that depend on the task, which you have coded but not benchmarked.

## 5.6 IFEval, all 541 prompts, strict

| Arm | Passed |
|---|---:|
| LLaDA | 209 |
| LLaDA-1.5 | **247** |
| Fusion of both | 226 |

Median answers were cut to between 13 and 20 words, so all scores are low. The comparison is paired, but the setting is poor.

---

# Part 6. What worked, what did not, and what we are doing about it

## 6.1 What worked

| # | What | Evidence | Strength |
|---|---|---|---|
| 1 | Finding the mechanism: position, not token | 722 and 715 against 724, plus a causal replay | Strong for one pair at one setting |
| 2 | Voting on finished answers | 934 → 1,057, rule fixed in advance | Strong. Not new, and one model is enough |
| 3 | Fewer tokens per step | +9 to +20 points on four tasks | Strong. Known in the field, but it changes how ensembles must be judged |
| 4 | Smaller blocks | +10 to +17 points on GSM8K | Strong |
| 5 | Making two tokenizers work on one canvas | From 1.2% to 38.3% after the shift fix, and to competitive scores after the projection fix | Strong as engineering |
| 6 | Fusion over the weaker model | Significant in several settings (Part 1.3) | Moderate |
| 7 | Fusion over LLaDA on MATH500 | 162 against 99 | Strong against LLaDA. Not against the best Dream |
| 8 | Fusion as a referee for disputes | More fixes than breaks in all eight tests | Found afterwards. A second LLaDA run does the same |

## 6.2 What did not work

| # | What | Evidence | Why, as far as we know |
|---|---|---|---|
| 1 | Averaging probabilities to beat the better model | Part 1, Finding 1 | It changes the order of writing. Fixes and breaks cancel |
| 2 | Attention as a guide for one model | Confidence alone did as well on 100 questions | Attention shows which tokens are unstable, not which are wrong |
| 3 | Looking one step ahead | +2.3 points for about six times the passes, p = .20 | It rewards certainty, and a model can be certain and wrong |
| 4 | Disagreement (JSD) as a signal | AUC .59 and .45 | It shows hard questions, not which model is right |
| 5 | Commit only when stable for three steps | GSM8K 754, HumanEval 12 of 164 | It commits too early. On HumanEval it ended after about 11 of 384 steps |
| 6 | Entropy gate | 815 against 833 without it, p = .41 | No measurable effect |
| 7 | Short hints and text transfer between models | True and false hints both 20 of 64 | The model reacts to the disturbance, not to the content |
| 8 | Hidden-state feedback from Dream (E15) | 208 against 214 of 384 for LLaDA alone | The cost in steps was larger than the benefit |
| 9 | Judging drafts by likelihood | 33 of 34 same choices, and AUC below .5 | Both models like fluent text, whether right or wrong |
| 10 | A probe reading both models | 90.5% against 89.0%, p = .65 | The better model already contains nearly everything |
| 11 | Mixing models in a vote | 1,054 against 1,057, p = .85 | Dream's different errors are offset by its lower accuracy (my reading) |

## 6.3 The one explanation that fits all of it

1. Both models are often right, but **write different correct solutions**.
2. Tokens cannot be changed once written, so **early order decides the solution**.
3. Averaging moves the order without knowing which model is right.
4. So it repairs and breaks at similar rates, and it also breaks answers both models had.
5. Useful evidence appears only when **an answer is complete** and can be compared.

Steps 1, 3 and 4 are measured. Step 2 is supported by one causal replay and by the position-only test. Step 5 is supported by the failed step-level signals and the successful vote. The chain as a whole is an interpretation.

## 6.4 What we are doing to fix it

| # | Experiment | Question it settles | Status |
|---|---|---|---|
| 1 | **Conversion test** (537560, 538200, 538201, 538202) | Does the second model add anything as a tester? | Queued. Estimated start 31 December, 04:32 |
| 2 | **Dream and LLaDA baselines at 256 steps with saved answers** | Are the GSM8K losses to Dream paired and significant? | Ready to submit |
| 3 | **End-marker fix, then rerun** | How much of the CTCA loss is a bug? | Code change below, not applied |
| 4 | **Fusion on MATH500 with five examples** | Does the last positive result survive? | Script ready. You planned to wait for 1 |
| 5 | Position-only and token-only on LLaDA + LLaDA-1.5, block 16 | Does the main finding hold in a normal setting? | Needs a config |
| 6 | One model at twice the steps, for every fusion result | Is fusion worth its compute? | Partly answered on GSM8K |
| 7 | Phase 1 best method with passes logged, next to confidence only | Is 78.5% more than extra passes? | Needs a config |

**If you can run only two things, run 2 and 4.** Run 2 turns a W&B-only comparison into a paired one. Run 4 decides your best positive claim. Do not count on having either before the pre-defense: the queue estimate for your current jobs is already 31 December, and run 4 needs about half a day on two GPUs.

### Commands to submit yourself

I have not run or tested these. Check the partition and time limits first.

**Run 2.** Default time in the script is 6 hours, which is too short at 256 steps.

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
sbatch --array=0 --time=24:00:00 scripts/tse/ctca/ctca_greedy_baseline_slurm.sh a scripts/tse/configs/ctca_gsm8k_256_top32_block16.conf
sbatch --array=0 --time=24:00:00 scripts/tse/ctca/ctca_greedy_baseline_slurm.sh b scripts/tse/configs/ctca_gsm8k_256_top32_block16.conf
```

`a` is LLaDA and `b` is Dream. `--array=0` is needed because the config reads the array number.

**Run 4.**

```bash
cd /home/juan.guevara/naruto/dllm-crosscheck
sbatch --gres=gpu:2 --mem=128G --time=24:00:00 scripts/crosscheck/slurms/math500_5shot.slurm.sh fusion
```

**Run 3, the code change.** In `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/projection.py`, function `match_decoded_tokens`, just before `matched_ids = sorted(matches)` (line 90):

```python
    # An end marker of the auxiliary model must stay an end marker.
    master_end_id = getattr(master_tokenizer, "eos_token_id", None)
    auxiliary_vocab = auxiliary_tokenizer.get_vocab()
    for marker in ("<|endoftext|>", "<|eot_id|>", "<|im_end|>"):
        auxiliary_id = auxiliary_vocab.get(marker)
        if auxiliary_id is not None and master_end_id is not None:
            matches[auxiliary_id] = master_end_id
```

Also change `PROJECTION_VERSION = 42` to `43` in `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/aligner.py`, line 30, so that the old tables are not reused. Add a unit test that checks both directions. Check that the new pairs do not end up among the anchors. Then rerun the setups of 486188, 486451 and 470124.

> **Do not edit anything under `/home/juan.guevara/naruto/dllm-crosscheck/dllm` before the conversion jobs finish, and do not switch its branch.** Those queued jobs load their code from that folder when they start.

### If the conversion test succeeds or fails

| Result | What you say |
|---|---|
| Beats both controls | "The second model is useful as a tester." Then confirm on the 800 unused questions before calling it a result |
| Beats plain reruns, but not self-refilling | "Refilling a draft is a good test, and one model can do it alone" |
| Beats neither | "At this setting we found no use for the second model beyond a rerun." The thesis is then a study of when fusion does not pay |

All three complete the story. The thesis does not depend on a positive outcome.

---

# Part 7. The presentation

## 7.1 The main advice

**Do not present this as a method that wins. Present it as a question you answered.** A committee will attack a weak win for an hour. It will respect a clear negative result with a mechanism, controls and a next step.

Three rules:

1. **Say the bad news yourself, early.** By slide 3 at the latest.
2. **Show fixes and breaks, not only accuracy.** It is your signature figure.
3. **Correct the HumanEval claim before anyone asks.** "I ran the control, and it explained the gain" is a strong sentence.

## 7.2 Slides

About 20 minutes. Cut 5, 11 and 12 if you have less.

| # | Slide | Show | Say |
|---|---|---|---|
| 1 | Title and question | One sentence | "Can two diffusion models write one answer together?" |
| 2 | How diffusion models write | A canvas filling up in 3 to 4 frames | "Many blanks per step, any order, no way back" |
| 3 | The answer in one slide | Three lines | "Averaging does not beat the better model. I can show why. That tells us what to use the second model for" |
| 4 | TSE | `P = ½ P_A + ½ P_B`, then commit the most confident blanks | "Two decisions are made at once: where to write and what to write" |
| 5 | Why more than one model | 68.9% for one rule, 72.7% for a unanimous vote of three rules at twice the passes | "Three rules on one model agreed most of the time. So I moved to different models" |
| 6 | CTCA | Two token strips lined up on the same text | "LLaDA and Dream cut text differently. CTCA translates positions, then words" |
| 7 | **Main result** | [fixes_and_breaks_all.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/fixes_and_breaks_all.png) | "Every row has two sides. Fusion repairs about as many answers as it breaks" |
| 8 | A gain that was not one | [humaneval_suppression.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/humaneval_suppression.png) | "My abstract reported +9 points. LLaDA was stopping too early. With that fixed, the gain is gone" |
| 9 | **Why: where, not what** | [position_vs_token.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/position_vs_token.png) | "I separated the two decisions. Position explains nearly everything" |
| 10 | It breaks shared successes | The table in Finding 3 | "In 19% of the questions both models solve, the fused answer is wrong" |
| 11 | When in decoding | [quarter-accuracy-and-fixes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-accuracy-and-fixes.png) | "Nearly all the change comes from the first quarter" |
| 12 | Decoding settings matter more | [04-gsm8k-block-size.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/04-gsm8k-block-size.png) | "So a fair baseline needs the same number of passes" |
| 13 | What does work: agreement | [voting_gsm8k.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/voting_gsm8k.png) | "When both give the same answer, it is right 96% of the time. But one model voting with itself does as well" |
| 14 | What I am running now | A three-box sketch: draft, hide, does the other model change its mind? | "The second model as a tester. The controls are fixed. The jobs are queued" |
| 15 | Contributions and plan | The six claims of Part 1.3, shortened, and the fix table | End with the sentence from Part 1.4 |

**Backup slides:** the end-marker leak with [end_token_leak.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/end_token_leak.png), GSM8K at 256 steps with [gsm8k_matched_256.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/gsm8k_matched_256.png), the comparison with TIE, the counterfactual experiment E14, the JSD plot, the linear probe, the MATH500 table and the MBPP table.

## 7.3 Numbers to know by heart

| Number | Meaning |
|---|---|
| 1,319 | GSM8K questions |
| 893 / 827 / 872 | LLaDA, Dream, best fusion on GSM8K at 64 steps |
| +189 / −210 | Fixes and breaks of that fusion |
| 722 and 715, against 724 | Position only and token only, against full fusion |
| 30 → 56 | LLaDA on HumanEval after the stop fix |
| 675 of 700 | Right when both models agree (numeric match) |
| 1,057 and 1,054 | Vote of one model, vote of two models |

## 7.4 Sentences to avoid

| Do not say | Say |
|---|---|
| "Fusion improves HumanEval by 9 points" | "The apparent gain came from LLaDA's early stop" |
| "Fusion does not work" | "Averaging at every step showed no reliable gain over the better model in our settings" |
| "Matched compute" | "Matched steps. Fusion uses twice the passes" |
| "Generalized to many models" | "Formulated for many, tested with two" |
| "We proved that order causes the errors" | "Fusing only positions reproduces the effect, and one causal replay confirms it" |
| "Nobody has done this" | "To our knowledge" |
| "The bug explains the loss" | "The bug contributes. We have not measured how much" |

---

# Part 8. Committee questions and answers

Here "I" is you.

## 8.1 The hard ones

**1. Your title promises soft ensembling. It does not work. What is the contribution?**
A method that makes the test possible, and an answer to the question. I show that averaging acts through the order of writing, that it breaks answers both models had, and that the evidence worth using appears in finished answers. That tells others when not to spend twice the compute.

**2. The abstract says +9.15 points on HumanEval. Is that true?**
The number is correct, but the comparison was not fair. LLaDA was ending 108 of 164 answers almost immediately. I ran the control. Fixing that alone gives 56 against 59 for fusion, and 55 for fusion with the same fix. I withdraw the claim.

**3. Then what did fusion do on HumanEval?**
Mostly it stopped LLaDA from ending too early. The other model gave no support to the end marker, so its probability fell from about 1.0 to 0.5. That was partly an accident of the projection.

**4. TIE reports a clear gain with LLaDA and Dream. Why don't you?**
TIE does something different. It chooses the more stable model and copies its partial answer. It does not average. It also uses LLaDA-1.5 and other settings. In my setup TIE reached 79.0 to 79.1%, below Dream alone at 82.6%, though I have only the total score for those runs. My result is about averaging, and it does not contradict theirs.

**5. Is this only a bug in your projection?**
No. The two LLaDA models share a tokenizer and need no projection, and there is still no gain. My union and SA-CTCA variants handle end markers correctly and do not win. The LLaDA-led GSM8K run at 256 steps has only three leaked answers and still loses. The bug is real and I will fix it, but it cannot be the whole story.

**6. Fusion uses two models. Is your comparison fair?**
It favors fusion, which has twice the passes, and it still does not win. Against one model with the same number of passes it would look worse.

**7. Could you have missed a small gain?**
Yes. On GSM8K I could reliably detect about 3 points, on IFEval about 4 and on HumanEval about 8. I claim no *reliable* gain, not zero gain.

**8. If at least one model is right on 81.6%, why can you not reach it?**
That number comes from a cheat that knows the answers. Part of it is chance: two samples from one model also cover more questions than one. To use the rest, I need a signal that says which model is right. Finding that signal is the open problem.

## 8.2 Method

**9. Why equal weights?**
It was the simplest choice that needs no tuning. MBPP and IFEval show its weakness when one model is stronger. Entropy and margin weights are implemented but not yet benchmarked.

**10. How is the token chosen when the models disagree?**
The averaged probability decides. In practice the token rarely changes. What changes is which blank reaches the top of the list.

**11. What does CTCA do with a word that is one token in one model and two in the other?**
If the text can be split exactly into tokens of the master, the first piece receives the probability, and only if enough blanks remain to the right. Otherwise it falls back to similarity. That fallback is where the end markers went wrong.

**12. Why not simply use two models with the same tokenizer?**
I did, to isolate the mechanism. But those models are close relatives, with a divergence of about 0.002, so they have little new to tell each other. More different models have different tokenizers.

**13. Why does the order matter so much?**
Tokens cannot be changed after they are written. One replay shows it: moving a single commitment at the first step changed a correct 400 into 375.

**14. Did your consensus signal fail?**
It did not predict which questions fusion would fix. As a ranking rule it made results worse. As a mild penalty it changed 0.12% of steps, so that version was not really tested.

## 8.3 Experiments

**15. Why are your baselines below the published numbers?**
Mostly fewer steps and fewer tokens. With one token per step, my Dream score is 82.6%, close to the 82.0% listed upstream. HumanEval stays below the published value, and I say so.

**16. Why does LLaDA score 37, 55, 68 and 78% in different tables?**
Eight, four or one token per step, and different block sizes. I always compare within one setting.

**17. How many random seeds?**
One. Decoding is greedy, so a rerun gives the same text. The uncertainty comes from the sample of questions, and I use paired tests for it. Changing the batch size can change some outputs through rounding.

**18. Did you tune on the test set?**
Early phases explored on GSM8K test questions, and I treat them as exploration. The voting test had its rule fixed before the run. The 768-question replication used training questions and a frozen rule. Both came out negative.

**19. You ran many tests. Did you correct for that?**
Within some experiments, yes. Across the thesis, no. My negative claims do not depend on it. Single p-values near .05 should not be trusted, and I do not build on them.

**20. Your 78.5% from September is higher than most of the ensembles. Why move on?**
It used more passes than the baseline, and plain LLaDA reaches 78.2% with one token per step. The setups differ, so I cannot claim a gain. The control with equal passes is on my list.

**21. Your cascade reached 74.3%. Why not present that?**
I designed it on the test questions. Replacing its fusion step with one more plain run gives nearly the same score, 976 against 980.

**22. Why does the vote with two models not win?**
Dream makes different errors but is weaker at that setting. At 256 steps Dream is the stronger model, so the answer could change there. I have not tested that.

**23. Is voting new?**
No. Self-consistency and First-to-Repeat already do this. I use voting as a control. The finding is that the second model adds nothing at equal runs, in this setting.

**24. Does a mean effect near zero hide questions where fusion helps?**
Yes, there are fixes in every run. I looked for a way to predict them from disagreement, entropy, timing and likelihood. None worked reliably.

**25. A recent paper says messages between diffusion models do matter. Your E15 says no. Why?**
The paper is [Hidden Messages Between Diffusion Language Model Agents](https://arxiv.org/abs/2610.28905). Their abstract reports that swapping messages changes the receiver, and that one late transfer beat four repeated ones. I used repeated feedback, and an unrelated message did as well as the real one. The training of my message channel also showed no benefit. So my result is about that design.

## 8.4 Outlook

**26. What would make fusion work?**
A signal for which model is right, models of similar strength with different errors, and a task where answers can be checked. My current test follows from that.

**27. What if the conversion test fails too?**
Then I have shown that at this setting a rerun of one model is as good as a second model. That is a useful warning, because multi-model papers often leave out the equal-pass, same-model control.

**28. How will you finish?**
Fix the end markers and rerun, complete the paired baselines, run the five-example MATH500 fusion, repeat the position test at block 16, and report the conversion test whatever its result.

**29. Does this apply to larger or newer models?**
I do not know. I tested three models of 7 to 8 billion parameters. The mechanism depends on writing without revision, so models that can revise tokens may behave differently.

**30. What is the one thing we should remember?**
Two models can know different things and still not help each other when they write together. Compare finished answers, and always compare with one model run twice.

---

# Part 9. Related work and where you stand

I opened the pages for TIE, First-to-Repeat, the agreement audit, BMC and dVoting. The others I know from abstracts, search results or your notes. Read each one before you cite it.

| Work | What it does | Relation to you |
|---|---|---|
| [TIE, "Who Should Lead Decoding Now?"](https://arxiv.org/abs/2606.16281) (June 2026) | Tracks which diffusion model is more stable and passes its partial answer to the others. LLaDA-1.5 + Dream | **Closest work.** It selects, you average. Cite it on the first related-work slide |
| [DeePEn](https://arxiv.org/abs/2404.12715) | Averages the token distributions of autoregressive models with different vocabularies | It also compares tokens through shared anchors, like your CTCA fallback. You bring this to diffusion models |
| [When to Ensemble](https://arxiv.org/abs/2510.15346) | Finds the token positions where an autoregressive ensemble is worthwhile | Same question, other model family |
| [dVoting](https://arxiv.org/abs/2602.12153) | One diffusion model. Finds unstable tokens across samples and regenerates them by voting. Reports +6 to +8% on GSM8K | A strong same-model baseline. It supports your finding that one model with more runs is hard to beat |
| [BMC](https://arxiv.org/abs/2604.16565) | Masks and rebuilds an answer with the *same* model to test its stability | Closest to the conversion test, which uses *another* model |
| [First-to-Repeat](https://arxiv.org/abs/2612.08857) | Samples until an answer appears twice | Your voting rule. Cite it as theirs |
| [Agreement audit](https://arxiv.org/abs/2607.08065) | Agreement is a positive but weak sign of correctness, and over-confident for very consistent models | Limits your agreement result. GSM8K is an easy case for it |
| [ModelSwitch](https://arxiv.org/abs/2504.00762) | Switches between models when one is inconsistent | Related to your cascade |

**TIE's reported numbers** (their Table 3):

| | LLaDA-1.5 | Dream | TIE |
|---|---:|---:|---:|
| GSM8K | 78.77 | 78.39 | 83.47 |
| MATH500 | 37.4 | 48.0 | 48.6 |
| MBPP | 53.16 | 63.23 | 64.17 |

One of your plans quotes 83.62 for GSM8K. Check which is right in the latest version. In the parts I read, TIE says that averaging next-token distributions does not carry over directly to diffusion models, and it reports no averaging baseline. **That is your place in the literature:** you ran the experiment they describe as difficult, and you explain its result.

---

# Appendices

## Appendix A. Commit index

All 91 commits by you from 10 May to 18 December 2026, on all branches. `df11039` and `0050d45` are rebased copies of `6985b23` and `f1bd0af`, so there are 89 different ones. The last column is the section that explains the commit.

| Commit | Date | Message | Section |
|---|---|---|---|
| `6985b23` | 2026-05-10 | use epiplexity with noise distro model duel for tulu3 sft | P1.4.1 |
| `f1bd0af` | 2026-05-17 | Add multiple experiments to check if duel is correct | P1.4.2 |
| `042698e` | 2026-06-01 | Epiplexity Oracle + Guide Model untested | P1.2.1 |
| `b6da3c4` | 2026-06-03 | Epiplexity Oracle with Entropy Drop | P1.3 |
| `efee690` | 2026-06-05 | Use Decoding Error Reduction proxy | P1.3 |
| `bac5e46` | 2026-06-09 | Ablasion study with different path selection logic | P1.3 |
| `ab4263e` | 2026-06-11 | Exploring Hybrid Epipath with more proposal families | P1.3 |
| `6cd90e5` | 2026-08-29 | Reproduce the Ablation Study for Multiple Path Selections | P1.6.1 |
| `dbb3be0` | 2026-08-30 | Ablation: add new insights | P1.6.2 |
| `70f114b` | 2026-08-31 | Ablasion: try humaneval | P1.6.3 |
| `6cda6a2` | 2026-09-01 | Pivot: We try attention correlation | P1.3 |
| `df11039` | 2026-05-10 | use epiplexity with noise distro model duel for tulu3 sft | P1.3 |
| `0050d45` | 2026-05-17 | Add multiple experiments to check if duel is correct | P1.3 |
| `64a337f` | 2026-09-01 | Merge origin/redo/path-selection-ensemble | P1.3 |
| `3161c5f` | 2026-09-01 | feat: add dependency-guided discovery foundation | P1.7 |
| `0ff2235` | 2026-09-04 | feat: add dependency-guided adaptive decoding pipeline | P1.7 |
| `f8e2ea7` | 2026-09-09 | Ablasion study for good parameters | P1.8 |
| `793459d` | 2026-09-11 | Fixed candidate size with seed and companion correction | P1.9.1 |
| `f911c48` | 2026-09-15 | Experiments: with attention based seed-companion generation | P1.9.2 |
| `7f90766` | 2026-09-15 | No testing during GPU job | P1.9.2 |
| `5416306` | 2026-09-17 | Dependency aware max confidence working | P1.10 |
| `a8ca4d8` | 2026-09-18 | workspace setup | P1.3 |
| `de17d9b` | 2026-09-20 | Simple token selection ensemble | P1.11.1 |
| `10a8fdd` | 2026-09-24 | Hard ensemble with all proposed tokens | P1.11.4 |
| `f9f058b` | 2026-09-25 | TSE: initial two model forwards | P2.4.1 |
| `037f31e` | 2026-09-25 | TSE: test baseline two gpus setup | P2.4.1 |
| `d12dec7` | 2026-09-25 | TSE: fix conda activation error | P2.4.1 |
| `7f0c477` | 2026-09-25 | TSE: fix conda activation error | P2.4.1 |
| `10f85b3` | 2026-09-25 | TSE: fix conda activation error | P2.4.1 |
| `c5709da` | 2026-09-25 | TSE: phase 2 testing with more decoding steps | P2.4.1 |
| `b65538a` | 2026-09-25 | TSE: phase 2 testing with instruction model logits | P2.4.1 |
| `b9ccaa8` | 2026-09-25 | TSE: probability fusion and scoring | P2.4.1 |
| `8a1e914` | 2026-09-25 | exclude some gpus | P2.4.1 |
| `d645794` | 2026-09-25 | TSE: dynamic model weights | P2.4.1 |
| `05b50dc` | 2026-09-25 | TSE: dynamic model weights slurm scripts | P2.4.1 |
| `ec2a958` | 2026-09-25 | TSE: initial benchmark | P2.4.1 |
| `48c63af` | 2026-09-25 | TSE: initial benchmark with modified steps | P2.4.1 |
| `0009332` | 2026-09-25 | tqdm progress | P2.2.1 |
| `375e850` | 2026-09-26 | TSE Experiment: softmax temperature on same instruct checkpoint | P2.4.2 |
| `48d2d8b` | 2026-09-26 | TSE Experiment: moe instruct and instruct td | P2.4.2 |
| `058a6c9` | 2026-09-28 | CTCA implementation for two models | P2.4.3 |
| `19b0ffe` | 2026-10-01 | Timer and speed optimizations: topk vocab projection + batch_size + caching | P2.4.3 |
| `c097d0c` | 2026-10-06 | Relative anchor sandbox | P2.4.3 |
| `d8c6b0b` | 2026-10-07 | Relative Anchor Space + Use Max Fused Prob | P2.4.3 |
| `54bfbd0` | 2026-10-13 | CTCA unit test evaluation | P2.4.4 |
| `659cc74` | 2026-10-14 | feat(tse): record probability fusion experiment | P2.4.4 |
| `1e09274` | 2026-10-14 | feat(ctca): add native baseline experiments | P2.4.4 |
| `4b06213` | 2026-10-14 | docs(experiments): add tracking and evaluation protocol | P2.4.4 |
| `d2953e9` | 2026-10-14 | feat(visualization): add CTCA alignment demo | P2.4.4 |
| `340d9e7` | 2026-10-15 | feat(eval): add suppression and running metrics | P2.4.5 |
| `92e667b` | 2026-10-15 | feat(experiments): add CTCA parity evaluation suite | P2.4.5 |
| `ebf9f66` | 2026-10-15 | chore(slurm): standardize run diagnostics | P2.4.5 |
| `b5843ee` | 2026-10-18 | feat(tse): bind suppression to model tokenizers | P2.4.5 |
| `174c0da` | 2026-10-18 | chore(experiments): harden parity retries | P2.4.5 |
| `15dbbdb` | 2026-10-18 | docs(research): add ensemble study plan | P2.4.5 |
| `4855af7` | 2026-10-18 | feat(experiments): add LLaDA-master CTCA ablation | P2.4.5 |
| `647f4be` | 2026-10-18 | test(tse): add LLaDA alpha-one equivalence check | P2.4.5 |
| `771d6ba` | 2026-10-18 | feat(tse): support independent model few-shot prompts | P2.4.5 |
| `b9f28a7` | 2026-10-18 | exp(tse): define prompt and temperature ablations | P2.4.5 |
| `72f2b2c` | 2026-10-18 | exp(tse): schedule pending runs in four jobs | P2.4.5 |
| `8c991fa` | 2026-10-26 | Add entropy commit ranking to native and CTCA samplers | P2.4.6 |
| `563ecbd` | 2026-10-26 | Add entropy comparison and Dream diagnostic launchers | P2.4.6 |
| `3c1f489` | 2026-10-26 | Track entropy and Dream diagnostic protocols | P2.4.6 |
| `7a08b62` | 2026-10-27 | exp(ctca): record Dream no-suppression baselines | P2.4.6 |
| `c98b5b9` | 2026-10-27 | exp(ctca): add dual-master no-suppression controls | P2.4.6 |
| `bcfbc22` | 2026-10-27 | exp(ctca): add one-question component trace | P2.4.7 |
| `65314d6` | 2026-10-27 | exp(ctca): add two-question top-k trace viewer | P2.4.7 |
| `0f79748` | 2026-10-30 | Add CTCA projection and GSM8K replay diagnostics | P2.4.7 |
| `841f98a` | 2026-11-17 | feat(ctca): add distribution projection and consensus commit ranking | P2.4.8 |
| `7598fd2` | 2026-11-17 | feat(ctca): add reproducible replay and native span diagnostics | P2.4.8 |
| `3e85e18` | 2026-11-17 | exp(ctca): track tuned GSM8K and exact-shared HumanEval studies | P2.4.8 |
| `25df7ff` | 2026-11-24 | feat(ctca): add cross-tokenizer ensemble pilots and experiment tracking | P2.4.9 |
| `78f16d4` | 2026-11-24 | feat(tse): align CTCA projection and greedy GSM8K evaluation | P2.2.4 |
| `dd960c0` | 2026-12-02 | fix(pipelines): load RL dependencies on demand | P3.3 |
| `31a0798` | 2026-12-02 | feat(tse): add CTCA union sampler | P3.2.3 |
| `8b0b9f4` | 2026-12-02 | feat(tse): add full benchmark Slurm runs | P3.3 |
| `3d37bf5` | 2026-12-02 | feat(tse): trace CTCA projection distributions | P3.3 |
| `3660967` | 2026-12-02 | docs: update repository agent instructions | P3.3 |
| `6b08379` | 2026-12-08 | fix(tse): extract final answers before scoring MATH500 | P3.3 |
| `26090b0` | 2026-12-08 | feat(tse): align benchmark commit confidence and run settings | P3.3 |
| `a9272bf` | 2026-12-08 | feat(tse): add full GSM8K and HumanEval union launchers | P3.3 |
| `ecc9627` | 2026-12-08 | docs: add CTCA methodology and benchmark reports | P3.3 |
| `7cdd2fe` | 2026-12-08 | docs: record sacct limitation | P3.3 |
| `d16d959` | 2026-12-11 | Add TSE GSM8K study and decoding diagnostics | P4.3 |
| `2589fd0` | 2026-12-14 | Pin GSM8K equal-budget fusion window sweep | P4.3 |
| `bd77442` | 2026-12-14 | Scale GSM8K fusion windows by decoding percentage | P4.3 |
| `8a96e5e` | 2026-12-14 | Cover decoding with four adjacent GSM8K fusion windows | P4.3 |
| `e28f728` | 2026-12-14 | Support running the quarter sweep from a pinned source export | P4.3 |
| `e0712df` | 2026-12-14 | Add controlled single-commit GSM8K replay | P4.3 |
| `c132caa` | 2026-12-14 | Back up TSE GSM8K experiments and continuation plan | P4.3 |
| `b986c2a` | 2026-12-18 | Update CTCA report and add GSM8K projection runs | P2.2.4 |

**Saved on 29 December**

These 30 commits hold work that was done earlier but had not been committed. Their dates do not show when the work was done. The commit that adds this report comes after them and is not listed.

| Commit | Worktree | Message |
|---|---|---|
| `4068849` | dllm-epiplexity | feat(ctca): add span alignment modules for SA-CTCA |
| `a0e7e78` | dllm-epiplexity | feat(ctca): add span-aligned sampling and stability experiments |
| `f62b98c` | dllm-epiplexity | exp(ctca): add stable3 and entropy gate launchers |
| `b12a20d` | dllm-epiplexity | exp(ctca): add SA-CTCA pilot and 128-question launchers |
| `b3f400d` | dllm-epiplexity | docs(ctca): add SA-CTCA design, plan and stage evidence |
| `6f59495` | tse-ensemble-building-through-experiements | feat(tse): add blockwise decoding, log pooling and JSD penalty |
| `d1ea9f3` | tse-ensemble-building-through-experiements | exp(tse): add HumanEval and IFEval fusion launchers |
| `65f3f2f` | tse-ensemble-building-through-experiements | fix(tse): activate conda safely in the commit replay launcher |
| `a2f3184` | tse-ensemble-building-through-experiements | exp(tse): add selective fusion replay |
| `646709e` | tse-ensemble-building-through-experiements | docs(tse): record December results and adaptive fusion plan |
| `8797e85` | tse-ensemble-building-through-experiements | docs: tell agents not to run GPU commands |
| `71cf665` | dllm-counterfactual | feat(counterfactual): add branch pilot and two-model diagnostic |
| `e4b6bc4` | dllm-counterfactual | feat(counterfactual): extend diagnostic for landscape and standalone runs |
| `d8050ef` | dllm-counterfactual | exp(counterfactual): compare standalone models and early signals |
| `33cae9a` | dllm-counterfactual | exp(counterfactual): map single-edit interventions |
| `9b27271` | dllm-counterfactual | exp(counterfactual): test commit timing and ripple effects |
| `9ddd57c` | dllm-counterfactual | exp(counterfactual): validate delays and sweep decoding settings |
| `b6da195` | dllm-counterfactual | exp(counterfactual): test temporary hints and their content |
| `bfdad7f` | dllm-counterfactual | exp(counterfactual): test auxiliary scoring of drafts |
| `dbf5e2c` | dllm-counterfactual | exp(counterfactual): add LLaDA and Dream text transfer |
| `4e6b74e` | dllm-counterfactual | exp(counterfactual): add recurrent hidden-state feedback |
| `ca7873a` | dllm-counterfactual | docs(counterfactual): document methods, feedback design and usage |
| `74ba667` | dllm-linear-probe | chore: adapt Slurm launcher and agent rules to this cluster |
| `1ff601a` | dllm-linear-probe | fix(pipelines): load RL dependencies on demand |
| `b5c58e6` | dllm-linear-probe | exp(linear-probe): probe Dream and LLaDA for an intermediate digit |
| `bd3118c` | dllm-linear-probe | exp(referee): settle disputes with fusion instead of writing answers |
| `23f722a` | dllm-linear-probe | exp(conversion): add cross-model draft conversion test |
| `40b08c8` | dllm-crosscheck | exp(crosscheck): score saved answers with both models |
| `7fe8ccb` | dllm-crosscheck | exp(math500): add five-example baselines |
| `c4dea16` | dllm-crosscheck | exp(agreement): compare mixed and same-model voting on GSM8K |

**Branches**

| Branch | What it holds |
|---|---|
| `dllm-epiplexity-denoising-path` | May and June: epiplexity in training, then at decoding time |
| `redo/path-selection-ensemble`, `path-selection-algo`, `good/corrected-seed-attention`, `hypothesis/reversal-failures`, `experiment/ensemble` | August and September: attention-guided selection, its correction and the first vote |
| `tse-dllm`, `ctca-correction-plan`, `dllm-ensemble` | September to December: TSE, CTCA and the full benchmarks |
| `tse-ensemble-building-through-experiements`, `tse-gsm8k-window-sweep` | December: same-tokenizer study |
| `counterfactual-transfer`, `dllm-linear-probe`, `crosscheck-ensemble` | Local only, not pushed: Phases 5 and 6 |
| `main` | The original dLLM library |

---

## Appendix B. Figure catalogue

### Made for this report

| Figure | Shows | Use |
|---|---|---|
| [fixes_and_breaks_all.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/fixes_and_breaks_all.png) | Fixes and breaks of the main fusion runs against the better model | **SHOW.** The main result |
| [position_vs_token.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/position_vs_token.png) | Full, position-only and token-only fusion | **SHOW.** The mechanism |
| [humaneval_suppression.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/humaneval_suppression.png) | LLaDA and fusion on HumanEval, with and without the stop fix | **SHOW.** The correction |
| [voting_gsm8k.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/voting_gsm8k.png) | Voting with one and with two models | **SHOW** |
| [gsm8k_matched_256.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/gsm8k_matched_256.png) | GSM8K at 256 steps: fusion below both models | BACKUP |
| [end_token_leak.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/end_token_leak.png) | Share of answers with leaked end markers | BACKUP |

To rebuild them: `/home/juan.guevara/.conda/envs/dllm/bin/python /home/juan.guevara/naruto/dllm-crosscheck/thesis_report/make_figures.py`

The same-tokenizer study has 42 PNG files in `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/`. 36 are different, and all 36 were viewed. The W&B media folders hold copies.

Ratings: **SHOW** (main slide), **BACKUP** (appendix), **NO** (do not show).

### Recommended for slides

| Path | Shows | Takeaway | Caveat | Rating |
|---|---|---|---|---|
| [completed-run-analysis/02-paired-fixes-and-breaks.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/02-paired-fixes-and-breaks.png) | Left: mirrored bars of breaks (red) and fixes (green). Right: net change with 95% CI, for GSM8K b16, log-prob vs arithmetic, HumanEval, IFEval | Fusion flips many answers in both directions; only IFEval excludes zero, and it is negative | Second row compares two fusion rules, not fusion vs a model | **SHOW** |
| [completed-run-analysis/04-gsm8k-block-size.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/04-gsm8k-block-size.png) | A, B, fusion at block 256 vs 16; flexible (left), strict (right) | Schedule moves accuracy by 14 to 17 pp for every arm | Strict gains are far smaller (1 to 7 pp) | **SHOW** |
| [completed-run-analysis/01-accuracy.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/01-accuracy.png) | Bars for A, B, fusion on three benchmarks | Fusion lands near B on GSM8K, slightly above on HumanEval, between A and B on IFEval | No error bars; omits the JSD arm; HumanEval looks like a win but is two problems | **SHOW** with p-values spoken or added |
| [full-gsm8k-trajectory-review/early-disagreement-and-fusion-gain.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/full-gsm8k-trajectory-review/early-disagreement-and-fusion-gain.png) | Top: cumulative early JSD for fixes and breaks. Bottom: net gain by JSD quintile, both pairs | Curves overlap and the best quintile differs by pair, so JSD is not a selector | The tall Q4 bar (+8.3 pp) invites cherry-picking questions | **SHOW** |
| [prompt-window-sweep-quarters/analysis/quarter-accuracy-and-fixes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-accuracy-and-fixes.png) | Net gain with CI and fix/break bars for four quarters plus full fusion | First-quarter fusion causes nearly all the churn (71/71) for zero net gain | Prompt pair only | **SHOW** |
| [prompt-fusion-windows/analysis/four-fusion-fix-break-cases.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows/analysis/four-fusion-fix-break-cases.png) | Timelines of questions 828, 69, 1178, 569: first divergence (diamond) and final answer commit (dot) | A small early change surfaces as a different answer up to 60 steps later | Four selected cases; their answers lock late, unlike the typical median of 10 to 14 | **SHOW** as intuition |

There was no figure for the most important result, position-only against token-only. I made one: [position_vs_token.png](/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/figures/position_vs_token.png).

### Backup

| Path | Shows | Takeaway | Caveat | Rating |
|---|---|---|---|---|
| [main-full-gsm8k/paired_accuracy_analysis.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k/paired_accuracy_analysis.png) | Forest plot, fusion vs prompt A and vs prompt B, overall and by early-JSD bin | Near zero vs A, about +3.3 pp vs B | Bin CIs are wide; vs-B gain is over the weaker member | BACKUP, clean |
| [checkpoint-fusion-windows/analysis/early-late-accuracy-and-fixes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-fusion-windows/analysis/early-late-accuracy-and-fixes.png) | Early, late, full for checkpoints: −0.08, +1.06, +1.21 pp | Late does nearly as well as full | All CIs include zero; 7 vs 57 passes | BACKUP |
| [prompt-fusion-windows/analysis/early-late-accuracy-and-fixes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows/analysis/early-late-accuracy-and-fixes.png) | Same for prompts: −0.38, +0.53, +0.30 pp | Seven early steps cause 129 flips, no gain | Same confound | BACKUP |
| [trajectory-error-audit/trajectory-error-policy.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/trajectory-error-audit/trajectory-error-policy.png) | (1) type of first divergence among breaks, (2) step when the answer and first bad equation were fixed, (3) whether fusion was active at answer commit | Nearly all breaks begin as position changes; answers are often fixed before the faulty equation appears | **Partial:** Checkpoint-late is incomplete (33 breaks shown, 39 final); Q4 unobservable; no checkpoint quarters. Regenerate before showing | BACKUP after regeneration |
| [completed-run-analysis/03-fix-break-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/03-fix-break-trajectories.png) | Top: cumulative first-divergence point. Bottom: share of changed positions through decoding | Fix and break curves nearly coincide, so divergence time does not separate them | Bottom row compares canvases that have already diverged; dense | BACKUP |
| [full-gsm8k-trajectory-review/fix-break-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/full-gsm8k-trajectory-review/fix-break-trajectories.png) | JSD, top-token disagreement and commit changes by fill, for fixes, breaks, both right, both wrong | Bands overlap almost everywhere; position changes far exceed token changes | Left and right columns trace different paths | BACKUP |
| [full-gsm8k-trajectory-review/matched-trajectory-examples.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/full-gsm8k-trajectory-review/matched-trajectory-examples.png) | One fix and one break per pair with matched early JSD (docs 847/207, 681/895) | Same early disagreement, opposite outcome | Four hand-matched examples | BACKUP |
| [prompt-window-sweep-quarters/analysis/quarter-disagreement-and-correctness.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-disagreement-and-correctness.png) | JSD vs correctness of the ensemble, per quarter. AUC 0.66, 0.57, 0.59, 0.54 | For prompts, high JSD goes with *correct* answers, strongest at the start | Predicts difficulty, not benefit from fusion; the checkpoint pair reverses | BACKUP |
| [prompt-fusion-windows/analysis/early-late-start-disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows/analysis/early-late-start-disagreement.png) | Window-start JSD: correctness AUC 0.67 / 0.61, fix-vs-break AUC 0.55 / 0.41 | Predicts correctness somewhat, not fixes | Prompt pair only | BACKUP |
| [checkpoint-fusion-windows/analysis/early-late-start-disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-fusion-windows/analysis/early-late-start-disagreement.png) | Same for checkpoints: correctness AUC 0.44 / 0.38, fix-vs-break 0.53 / 0.42 | Direction reverses against the prompt pair, so no universal threshold | Two late quintiles exclude zero, uncorrected | BACKUP, pair with the previous one |

### Not for slides

| Path | Shows | Why not |
|---|---|---|
| [checkpoint-window-sweep-quarters/analysis/checkpoint-quarter-matched-1199.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-window-sweep-quarters/analysis/checkpoint-quarter-matched-1199.png) | Checkpoint quarters on 1,199 shared questions; Q4 +1.00 pp, CI above zero | **Stale:** made before Q4 finished. Final on 1,319 is +0.83 pp, p=0.052. Full-fusion label is cut off. Regenerate |
| [main-full-gsm8k/fusion_outcomes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k/fusion_outcomes.png) | Fix/break rate per early-JSD bin, net gain on a second axis | x labels overlap; the ±1 right axis flattens every gain. Use `paired_accuracy_analysis.png` |
| [cross-checkpoint-full-gsm8k/fusion_outcomes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k/fusion_outcomes.png) | Same for checkpoints (n=1,299) | Same layout faults |
| [main-full-gsm8k/decoding_disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/main-full-gsm8k/decoding_disagreement.png) | JSD, top-token disagreement, commit changes over decoding, prompts | Useful but superseded by `fix-break-trajectories.png`. JSD falls from about 0.006 to 0.002; token changes stay near zero |
| [cross-checkpoint-full-gsm8k/decoding_disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-full-gsm8k/decoding_disagreement.png) | Same for checkpoints on the fusion path (n=1,299, pilot questions excluded) | Same. JSD rises late instead of falling, but the traced path differs from the prompt figure |
| [prompt-fusion-windows/analysis/early-late-disagreement-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows/analysis/early-late-disagreement-trajectories.png) | JSD and position changes by correctness and by fix/break | Dense, wide bands; the late JSD spike for breaks rests on 35 cases |
| [checkpoint-fusion-windows/analysis/early-late-disagreement-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-fusion-windows/analysis/early-late-disagreement-trajectories.png) | Same for checkpoints | Same; here the late spike is in *fixes*, opposite to prompts |
| [prompt-window-sweep-quarters/analysis/quarter-start-disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-start-disagreement.png) | Window-start JSD, fix-vs-break AUC 0.53, 0.35, 0.14, 0.28 | The striking 0.14 comes from 5 fixes and 7 breaks |
| [prompt-window-sweep-quarters/analysis/quarter-fix-break-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-fix-break-trajectories.png) | Per-step trajectories by quarter | 5 to 10 cases per group after the first quarter |
| [prompt-window-sweep-quarters/analysis/quarter-correctness-trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/analysis/quarter-correctness-trajectories.png) | JSD and top-token disagreement for correct vs incorrect | Readable; same message as `quarter-disagreement-and-correctness.png` |
| [prompt-fusion-windows/window_trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-fusion-windows/window_trajectories.png) | Auto-generated JSD and position-change summary | The early column is a single point per group; zoomed axes exaggerate tiny differences |
| [checkpoint-fusion-windows/window_trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-fusion-windows/window_trajectories.png) | Same for checkpoints | Same |
| [prompt-window-sweep-quarters/window_trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/prompt-window-sweep-quarters/window_trajectories.png) | Same, four quarters | Different y-axis per panel; tiny groups |
| [checkpoint-window-sweep-quarters/window_trajectories.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/checkpoint-window-sweep-quarters/window_trajectories.png) | Same, final counts (59/56, 7/12, 13/7, 19/8) | Same. Useful only as the source of final checkpoint-quarter counts |
| [pilot-full-canvas/decoding_disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-full-canvas/decoding_disagreement.png), [pilot-full-canvas/fusion_outcomes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-full-canvas/fusion_outcomes.png) | Pilot, n=20 | Lines rest on one or two questions |
| [cross-checkpoint-smoke/decoding_disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-smoke/decoding_disagreement.png), [cross-checkpoint-smoke/fusion_outcomes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-smoke/fusion_outcomes.png) | Smoke, n=2 (identical files in `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/cross-checkpoint-two-gpu-smoke/`) | Pipeline check only |
| [pilot/decoding_disagreement.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot/decoding_disagreement.png), [pilot/fusion_outcomes.png](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot/fusion_outcomes.png) | Empty axes, n=0 (identical files in `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-retry/` and `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/pilot-cscc/`) | Failed runs |

**PDFs.** [completed-run-analysis/fusion-results-plots.pdf](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/tse-study/completed-run-analysis/fusion-results-plots.pdf) holds the same four figures as `completed-run-analysis`; good for vector export. [/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/gsm8k-fusion-research-brief.pdf](/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/gsm8k-fusion-research-brief.pdf) (6 pages) summarises D4 to D11; pages 3 to 5 are the best, page 1 has overlapping labels.

### Linear probe (4 figures, explained in section P6.1)

[prefix-0-dream.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/525414/prefix-0-dream.png), [prefix-0-llada.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/525414/prefix-0-llada.png), [raw.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/527185/raw.png), [standardized.png](/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/527185/standardized.png). All BACKUP.

### Interactive pages

- 22 trace pages in `/home/juan.guevara/naruto/dllm-epiplexity/.logs/ctca-disagreement-traces/437560/`, one per question and master. Each shows every committed token with both models' probabilities. Open `llada-master/doc-23/trace.html` for a live example.
- Two pages in `/home/juan.guevara/naruto/dllm-epiplexity/.logs/ctca-doc23/433483/434947/`, and one question audit in `/home/juan.guevara/naruto/dllm-epiplexity/.logs/ctca-gsm8k300-question-audit-20261104/`.

---

## Appendix C. What I could not verify

| Item | Effect |
|---|---|
| Phase 1 and all runs before 28 October have only W&B totals. The raw files are in `/home/sarthak.malla`, which this account cannot open | No paired tests for those runs. Copy those files if you still have access |
| The passes of the 78.54% run were not logged | "About 144" is an estimate |
| The LLaDA, Dream and TIE runs at 256 steps on GSM8K are W&B totals | The loss to Dream is tested without pairing. Run 2 in Part 6.4 fixes this |
| Some October runs may have reused prompts from a cache (section P2.2, note C) | Treat runs of 16 to 21 October with care |
| How much accuracy the end-marker defect costs | Unknown until a rerun |
| The count "at least one right on 205" for MATH500 | Taken from your log. Math-Verify could not run on the login node |
| How the "fixed in advance" rules of Phases 5 and 6 are documented | By file dates and your notes, not by commits. Commit such rules before a run in future |
| Recent citations in your plans | Only the ones marked in Part 9 were opened |
| Quoted published baselines in your notes | Taken from your notes unless Part 9 says otherwise |

## Appendix D. Where the evidence is

| What | Path |
|---|---|
| W&B totals of all runs | `/home/juan.guevara/naruto/dllm-crosscheck/thesis_report/evidence/` |
| Cross-tokenizer runs | `/home/juan.guevara/naruto/dllm-epiplexity/.logs/` |
| Saved projection tables (end-marker defect) | `/home/juan.guevara/naruto/dllm-epiplexity/.cache/ctca/` |
| Same-tokenizer runs and figures | `/home/juan.guevara/naruto/tse-ensemble-building-through-experiements/.logs/` |
| Counterfactual study | `/home/juan.guevara/naruto/dllm-counterfactual/counterfactual/results/` |
| Linear probe, referee, conversion | `/home/juan.guevara/naruto/dllm-linear-probe/.logs/` and `/home/juan.guevara/naruto/dllm-linear-probe/experiments/` |
| Crosscheck, voting, MATH500 with examples | `/home/juan.guevara/naruto/dllm-crosscheck/.logs/` and `/home/juan.guevara/naruto/dllm-crosscheck/experiments/` |
| Method report with the submitted abstract | `/home/juan.guevara/naruto/dllm-crosscheck/ctca_report.tex` |
