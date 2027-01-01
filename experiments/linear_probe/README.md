# Can Dream and LLaDA jointly expose an intermediate calculation?

The aim is to measure whether two frozen masked diffusion models make a digit easier to recover from a shared question before either generates a token. A positive result would motivate testing communication between the models. A probe cannot establish which reasoning path a model follows or whether communication improves generation.

**Status** — CPU integration checks passed. A partial split audit found 60 shared leaf expressions and zero duplicate questions across 100 probe-training examples and 2,000 test examples. The revised pipeline passed five CPU tests. Both pilot runs produced complete, identical scores. See entries 016–020 and the pilot results below.

## 01 · Reproduce Kudo Level 5

Use the [authors’ repository at the pinned revision](https://github.com/keitokudo/faithful-cot-multistep-arithmetic/tree/426e9aa86dfc187f5fa470c04027040e77ef9c6f) at /home/juan.guevara/naruto/faithful-cot-multistep-arithmetic. The adapter checks the commit and rejects tracked changes. All generated files live in the dLLM worktree. The previous 500-question experiment is retired.

For the three-step problem `a = 1 + b, b = 2 + c, c = 1 + 2; a = ?`, the first, middle and final values are 3, 5 and 6. The **middle digit** is primary. Read labels from the upstream variable names and answers, then independently check the arithmetic. Only the three solved demonstrations and current unsolved source enter the prompt.

| Upstream split | Seed | Rows | Purpose |
| --- | ---: | ---: | --- |
| train_3step | 42 | 100 | First three examples supply the shared demonstrations |
| valid_3step | 43 | 2,000 | Preserve the exclusion chain |
| test_3step | 44 | 2,000 | Fixed test set |
| probing_train_3step | 45 | 10,000 | Fit classifiers |

Native Jsonnet resolves the pinned authors’ Level 5 configs. The adapter calls DentakuDatasetGenerator and the authors’ character formatter. It saves the complete upstream splits, settings, hashes and reference solutions. The unmasked reference is separate from the prompt. The pilot takes a reproducible seed-42 sample within the two original probe splits after validating them. The full profiles use every row.

The [paper](https://arxiv.org/pdf/2412.01113) describes arithmetic-expression separation. The upstream generator checks whole passage–question pairs. We retain its samples and count shared ordered leaf expressions separately. Interpreting this test as generalization to unseen arithmetic expressions would require a separate split.

## 02 · Control the visible solution

The job compares Dream-v0-Instruct-7B with LLaDA-8B-Instruct. Both see identical problem text and demonstrations in their native chat templates. The first stage checks that all 12,000 reference responses round-trip, have exactly 67 identical token pieces including the newline, and match the expected arithmetic trace. A mismatch stops extraction. Each model uses its own token IDs. The saved plan fixes sample order, visibility and readout sites before inference.

These are controlled reference states. A prefix of length n reveals response indices 0 through n−1. Neither model samples or commits tokens. Native denoising and its block size remain outside this experiment.

| Prefix length | Eligible targets | Interpretation |
| --- | --- | --- |
| 0 | First, middle, final | No reference tokens |
| 25 | First, middle, final | Before the first result |
| 26 | Middle, final | After the first result |
| 45 | Middle, final | Before the middle result |
| 46 | Final | After the middle result |
| 65 | Final | Before the final result |

The random experiment reveals 17, 34 or 50 of 67 positions. Each target and seed (41, 42, 43) defines a permutation of eligible positions. Nested visible sets follow that order. The same mask applies to every example and both models, keeping the sampled positions independent of the answer. Compare seeds separately. The random states have different reveal counts from the prefix states, so a direct difference also reflects the amount revealed.

**Leakage check.** Keep indices 25, 40, 45, 60 and 65 hidden for the first target. Protect 45, 60 and 65 for the middle target, and 65 for the final target. These are result assignments, substitutions and downstream results. Identical digits elsewhere stay visible when selected. Legitimate arithmetic inference remains possible. The visible-input control includes literal operands, operators and any revealed earlier results.

## 03 · Extract once and fit probes separately

At each requested response position, cache all 28 Dream and 32 LLaDA hidden-state outputs, excluding embeddings. The final output includes final normalization. Store bfloat16 bits and ten digit logits with Dream’s prediction offset. Report hidden features at the actual masked site. Each cache has a completion marker keyed to the dataset, tokenizer IDs and plan. A probe-only job reads the cache without loading the MDLMs.

Use Kudo's one-layer classifier and digit label map with full-batch SGD at 0.001. Each target, position and state gets separate fits. Compare the two individual probes, their probability average and a classifier on concatenated states. Controls use two layers from one model, equal widths, shuffled Dream rows within split, visible input and both models’ digit logits. Report accuracy, cross-entropy and paired fixes and breaks. The primary pilot pair is Dream layer 21 and LLaDA layer 24. A layer scan is exploratory. Freeze comparisons before evaluating on fresh held-out data.

| Profile | Probe train / test | States | Readout sites | Epochs | Approximate feature storage |
| --- | --- | ---: | --- | ---: | ---: |
| pilot | 1,000 / 200 | 4 prefixes (0, 25, 26, 45) | Middle at 45 | 1,000 | 2.22 GB |
| prefix | 10,000 / 2,000 | 6 | Each eligible target at its own slot | 10,000 | 66.66 GB |
| random | 10,000 / 2,000 | 27 | Each protected target at its own slot | 10,000 | 149.99 GB |

Storage excludes dataset files and probe results. Selecting all masked positions can exceed 1 TB. Start with one state or a short list of positions. The 30-minute pilot limit is provisional. Use its timings to decide full-run limits and shard size.

## 04 · User-run commands

The launcher lives in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/slurms/`. Profiles in `/home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/conf/` inherit pilot.conf, then apply prefix.conf or random.conf. Only the user submits jobs.

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
launcher=/home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/slurms/pilot.slurm.sh
sbatch "$launcher"
```

The default is pilot, all stages, one GPU. To use the other partition, add `--partition=cscc-gpu-p --qos=cscc-gpu-qos` before the launcher. The optional positional arguments are profile, stage, prior extraction job ID, layer pairs, positions and state. Use an empty string for a skipped argument. Only one job should write a given extraction cache at a time.

```bash
# After the pilot completes, substitute its numeric job ID for 12345.
sbatch --job-name=probe-depth --time=04:00:00 "$launcher" pilot probe 12345 scan targets prefix-25

# Full-size single-state examples. Run separately after reviewing pilot timings.
sbatch --job-name=prefix-26 --time=04:00:00 "$launcher" prefix extract "" scan targets prefix-26
sbatch --job-name=random-41 --time=04:00:00 "$launcher" random extract "" scan targets random-middle-41-34
```

- Stage `extract` creates paired caches. Stage `probe` requires their job ID. Stage `all` runs both. To resume interrupted extraction after plan creation, pass the original ID to `extract`. Completed model-state combinations are skipped. Probe jobs use the original cache’s positions, data and states.
- Pair selection accepts `21:24`, a comma-separated list such as `7:24,21:8`, `scan` (32 relative-depth pairs covering every layer), or `grid` (896 combinations). Start small. Split expensive scans into lists of pairs.
- Position selection accepts `targets` (each target’s own position), `all` (every still-masked site), or comma-separated zero-based masked positions. Explicit sites are evaluated for each eligible target. Filter a single state with the last argument. Omitting it selects the whole profile.
- Slurm writes configuration and hardware to `/home/juan.guevara/naruto/dllm-linear-probe/.logs/<job-name>_<jobid>.out` and timing, errors and progress to the matching `.err`. Under `/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/<jobid>/`, inspect plan.json, source.json and readout/scores.jsonl. Per-example predictions are saved for up to 32 layer pairs. Append results and the next decision below.

## 05 · Remaining work

- [x] Integrate Kudo's generator and classifier, audit test response alignment, implement both controlled protocols and verify CPU fixtures.
- [x] Complete the pilot, inspect the full alignment count and numerical stability, and record stage timings.
- [ ] Review matched controls and paired outcomes before scaling. Estimate uncertainty across questions and masks and confirm promising pairs on fresh examples.
- [ ] If gains replicate, test downstream communication against equally supervised standalone fine-tuning.

## Chronological record

| Entry | Work and observations | Next step |
|---|---|---|
| 001 · 2026-12-24 | Verified the shared dLLM ancestor. Created the dedicated worktree. Main has two later local experiment commits. Both checkpoint families are cached. | Inspect split viability. |
| 002 · 2026-12-24 | A fully disjoint three-role split failed class coverage. Restricted the disjointness guarantee to the first two computations. Generated 500 unique chains. | Check the controls. |
| 003 · 2026-12-24 | Two CPU unit tests passed, covering generation, split isolation, label consistency, known-signal readout and mismatched-cache rejection. Python compilation and shell syntax checks passed. The login node lacks ~/.zshrc, so the Conda Bash hook activated dllm directly. | Check the input-only baseline. |
| 004 · 2026-12-24 | Seed 42 visible-input logistic probe scored 5/100, test log loss 2.2969, chosen C 0.001. Uniform chance is 10%. This small result cannot exclude other shortcuts. Placeholder arrays were used only for testing the evaluator. No GPU or Slurm command ran and no MDLM metrics exist yet. | User-run pilot. |
| 005 · 2026-12-24 | The user cloned the sibling repository after shell access to GitHub failed. Verified commit 426e9aa. Replaced the earlier generator and fitted logistic regression with the authors’ generator, formatter and linear classifier. The local reader resolves only their Level 5 configuration. | Check split overlap and label alignment. |
| 006 · 2026-12-24 | Both CPU integration tests passed on 24 upstream examples and synthetic known-signal features. The synthetic classifier reached 80% at eight epochs and 100% at 80 epochs. The production setting remains 10,000 epochs. No model scores yet. | Check the full dataset. |
| 007 · 2026-12-24 | The low-priority CPU process was killed during probing_train after completing 100 train, 2,000 valid and 2,000 test rows. The partial folder /home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/kudo-cpu-vSULIU is diagnostic only. | Regenerate from scratch in the user-run job. |
| 008 · 2026-12-24 | Reused the three complete upstream exclusion sets to generate the first 100 probing_train rows separately. Checked all labels against arithmetic. Zero complete questions overlapped test. Of 61 distinct training leaf expressions, 60 occurred among the 109 test leaf expressions. No GPU or Slurm commands ran. | Inspect full source.json, then model results. |
| 009 · 2026-12-24 | Audited the dllm Conda environment (Python 3.10.21). Both CPU tests passed. pip check reported no broken declared dependencies but warned about an invalid -ransformers distribution. The dLLM import failed because the unrelated RL trainer imports trl eagerly. Reused the lazy RL import from dllm-epiplexity. Both checkpoint configurations, tokenizer templates, mask IDs, ten digit tokens and all 4 Dream and 6 LLaDA shard paths then checked out. No model weights loaded. The CPU session warned about NVML. | GPU execution remains unverified. No packages were installed. |
| 010 · 2026-12-24 | Native jsonnet and logzero are absent. Current Level 5 adapters cover them. The optional command in the active dllm environment is `python -m pip install jsonnet logzero`. Native Jsonnet would be checked against the pinned reader. Removing that code requires a follow-up edit after verifying equivalence. The full upstream shell pipeline also has dependencies outside our adapter. | Retain compatibility until native comparison. |
| 011 · 2026-12-24 | Applied the user’s one-GPU Slurm template to linear-probe and dllm-train. Both request 64 CPUs, 64G memory and four hours. Corrected the default training entry point to the existing LLaDA SFT script. Verified matching headers except job names, Bash syntax, configuration files and the log directory. No jobs submitted. | Review the first user-run job’s separate output and error logs. |
| 012 · 2026-12-24 | Audited the configured workload. Two models process 12,000 prompts each at batch size four, requiring at least 6,000 total batched forwards. Three targets times 12 fits times 10,000 epochs gives 360,000 full-batch updates. Probability averaging adds no training. Four hours came from the Slurm template. No GPU timings exist. | Time a small end-to-end run before revising the full job limit. No job settings changed. |
| 013 · 2026-12-24 | CPU tokenizer audit on 2,000 Level 5 test reference solutions including terminal newline, without special tokens. Dream, LLaDA-1.5 and LLaDA-8B-Instruct produced identical token strings at all 67 response positions. First, middle and final results appear at zero-based indices 25, 45 and 65. The first two are reused at 40 and 60. The middle digit also occurs in 916 unsolved questions. Kudo’s default probe script iterates all saved layers and positions. | Proposed only. Verify training alignments before replay, mask target-dependent spans, and distinguish reference-prefix progress from native denoising. No extraction settings changed. |
| 014 · 2026-12-24 | Replaced the 16-mask two-depth pilot with a 67-position controlled experiment using original LLaDA-8B-Instruct and Dream. Verified exact token pieces, round trips, result assignments and substitutions on all 2,000 available test rows. Native Jsonnet and logzero are now installed. The four upstream settings matched the previous reader, which was removed. | Run the full alignment gate before any model extraction. |
| 015 · 2026-12-24 | Separated configurations, Slurm launcher and tests. Added prefix and random plans, per-position caches, layer comparisons and probe-only jobs. Five CPU tests passed, including stale-cache rejection and synthetic classifier checks. Both real tokenizers also passed a small plan-generation check. These are infrastructure checks only. No GPU or Slurm commands ran. | User-run 30-minute pilot. |
| 016 · 2026-12-25 | Jobs 519481 and 519483 on long, A100 40 GB, passed alignment on 12,000 references. Each wrote eight complete caches and all four readouts. Timed stages summed to 8m33s and 8m50s. Live scheduler records expired and accounting was unavailable. | Compare the saved outputs. |
| 017 · 2026-12-25 | Effective config, plan and score hashes matched. All per-example probability arrays and cached test digit logits matched exactly. Seed 42, 1,000 train, 200 test, 1,000 epochs, Dream 21 and LLaDA 24. Count once. | Validate against untrained digit rankings. |
| 018 · 2026-12-25 | Recomputed the 11 scores per prefix from saved predictions and checked the index-45 labels. Full in-memory audit was stopped, then completed by streaming the selected rows. LLaDA alone ranks the correct digit first in 142/200 cases at prefix 0 and all 200 cases at each later prefix. | Prioritize a layer scan using saved features at prefix 0 before new extraction. |
| 019 · 2026-12-25 | Verified paired accuracy and label alignment again. At prefix 0 the raw digit rankings were correct on 34 common questions, 108 LLaDA-only and 10 Dream-only. Both missed 48. Averaging digit probabilities fixed 4 and broke 14 versus LLaDA. | Evaluate readout sensitivity before inferring a representation gap. |
| 020 · 2026-12-25 | CPU-only exploratory refit on saved prefix-0 digit logits gave 23.5% for Dream, 77% for LLaDA and 77% for both. Adding Dream fixed nine and broke nine versus the fitted LLaDA baseline. | Verify on a fresh split, fit matched single-model baselines, and align Dream's prediction position before new claims. |

## Pilot results · 519481 and 519483

Accuracy in percent on the same 200 middle digits. The left four model columns are trained hidden-state probes. The last two select the largest of ten digit logits directly without fitting a classifier.

| Revealed tokens | Dream | LLaDA | Mean probabilities | Joint | Both digit logits, trained | Dream raw | LLaDA raw |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 30 | 17 | 29 | 29 | 56 | 22 | 71 |
| 25 | 27.5 | 17.5 | 21.5 | 23.5 | 100 | 67.5 | 100 |
| 26 | 32.5 | 33 | 34.5 | 37.5 | 100 | 83.5 | 100 |
| 45 | 75.5 | 71 | 79.5 | 81.5 | 100 | 100 | 100 |

The joint readout at prefix 45 fixed 21 cases and broke 13 versus the Dream two-layer control (77.5%, exact two-sided McNemar p = 0.23). At prefix 26 it fixed 12 and broke 8 versus the LLaDA two-layer control (35.5%, p = 0.50). The raw baseline assumes a digit is required at the known answer position. These comparisons measure digit recovery under reference masking, not free generation. All 109 distinct test leaf expressions occurred in training. The full questions were distinct.

### Interpretation and additional diagnostics · 2026-12-25

The training-set mode is zero (184/1,000). Always predicting it would get 38/200 (19%) on the test set. The prefix-25 joint classifier predicted zero 139 times. The two-layer LLaDA control at prefix 0 predicted zero 184 times. Check optimization and class-balanced metrics before interpreting a failed readout.

| Accuracy (%) | 0 | 25 | 26 | 45 |
| --- | ---: | ---: | ---: | ---: |
| Visible input | 17 | 17 | 19.5 | 19.5 |
| Dream two layers | 31 | 26 | 31.5 | 77.5 |
| LLaDA two layers | 20.5 | 14.5 | 35.5 | 62 |
| LLaDA two layers, equal width | 10.5 | 16 | 30 | 69.5 |
| Joint, equal width | 30.5 | 20.5 | 35 | 81.5 |
| Shuffled Dream with LLaDA | 18.5 | 21.5 | 31.5 | 70.5 |
| Arithmetic mean of digit-only probabilities | 66 | 99.5 | 100 | 100 |
| Mean of raw digit logits | 60.5 | 99 | 99.5 | 100 |

The final two rows use cached ten-digit scores and restrict the choice to 0–9. Both model hidden states were read at response position 45. Dream uses position 44 to predict position 45, whereas LLaDA uses 45. A readout at the same physical site and one at the same predictive site answer different questions. Position 44 was not cached.

For the exploratory refit use job 519481, original pilot split, prefix 0, train-only column means and population standard deviations, append a constant, zero-initialize a ten-class weight matrix, and run 1,000 full-batch softmax gradient updates with step size 0.1 on mean cross-entropy plus 0.0005 times squared weight norm (including bias). Test losses in nats were 1.905, 0.637 and 0.672 for Dream, LLaDA and joint. Compared with the original digit-logit classifier we varied scaling, learning rate, regularization and initialization together. This post hoc result only shows sensitivity to the training procedure. The held-out set was already inspected. No MDLM weights were read or updated for these diagnostics.

## Experiment 1 · Validate individual probes before cross-model comparisons

The source is job 519481. Job 519483 duplicated it. Start with the fully masked response. The user can launch the remaining states once timing and numerical behavior are known.

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
sbatch scripts/linear_probe/slurms/validation.slurm.sh 0
```

For the other states use `sbatch --job-name=probe-later scripts/linear_probe/slurms/validation.slurm.sh 25,26,45`. Omitting the prefix argument runs all four. The one-hour allocation is provisional. Settings live in /home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/conf/validation.conf. No model weights or new inference are needed.

- Fit each of 28 Dream and 32 LLaDA layers twice at position 45. Compare raw activations with per-coordinate standardization learned only on fitting rows. All probes use a ten-class linear layer, full-batch SGD and learning rate 0.001. Record ten checkpoints through 10,000 epochs.
- Make one stratified 800/200 fit/validation split within the 1,000 pilot training questions, shared across states, layers and models. Select the layer and epoch with minimum validation cross-entropy for each preprocessing choice. Also choose an epoch for each final layer. Refit on the 1,000 training examples and compare with the original pilot setting and cached ten-digit LM scores. The 200 pilot test examples have been inspected, so the analysis remains exploratory.
- Check validation versus training loss, accuracy, macro recall (balanced accuracy) and the fraction assigned to the most frequent predicted class. Raw digit scores measure restricted choice at a known location. The LLaDA head and probe use site 45. The Dream head uses 44, so its comparison is a reference only. A matched-site Dream check would require new extraction.
- Inspect /home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/<jobid>/ for summary.jsonl, split.npz, per-model CSV curves, PNG plots and held-out logits. Verify that the pilot replay agrees with the original job, inspect collapse and convergence, then decide which readouts to carry into Experiment 2.

### Validation work log

| Entry | Work and results | Next step |
|---|---|---|
| 021 · 2026-12-25 | Confirmed all eight cache markers, dimensions, digit accuracies and class counts using a streaming CPU check after the larger import check was killed. Added a separate validation launcher and config. Four CPU checks passed, including numerical parity with the upstream classifier on a small fixture. The first test process was killed after printing success and the rerun completed cleanly. Shell syntax passed. | User-run prefix 0 validation, then review before Experiment 2. No GPU jobs launched by the agent. |
| 022 · 2026-12-26 | Validation job 525414 completed prefix 0 on cache 519481 in 7m56.569s of timed execution. Verified the cache hash, disjoint split, all 1,200 checkpoint rows by count and both pilot prediction replays. Recomputed accuracy, balanced accuracy and log loss from saved logits. | Review layers 24–25 for Dream and 30–32 for LLaDA before joint training. |
| 023 · 2026-12-26 | Exploratory mean of Dream standardized layer 24 and LLaDA raw layer 32 probe probabilities scored 177/200. Dream alone got 14 of LLaDA's 22 misses right. Averaging fixed 14 and broke 15. These are separate probes chosen for inspection on the pilot. | Compare joint against matched standalone readouts on validation data. |

### Fully masked validation results

Job directory `/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/525414/`. Fit 800 examples, select by loss on 200 validation examples, refit on all 1,000, then evaluate on the same 200 pilot test questions.

| Model and scaling | Selected layer | Epoch | Validation loss | Test accuracy | Balanced accuracy | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Dream raw | 25 | 10,000 | 0.939 | 70.5% | 68.3% | 0.953 |
| Dream standardized | 24 | 10,000 | 0.924 | 73.5% | 72.4% | 1.010 |
| LLaDA raw | 32 | 2,000 | 0.553 | 89% | 87.9% | 0.381 |
| LLaDA standardized | 32 | 2,000 | 0.558 | 87% | 86.0% | 0.368 |

At 1,000 epochs the raw LLaDA validation accuracy rose from 14.5% at layer 24 to 82.5% at 32. At layer 24, even 10,000 epochs reached only 17.5%. The last layer includes final normalization. LLaDA's raw layer-32 classifier fixed 40 and broke four versus its own digit head. Dream's head uses a different position. These supervised readouts establish digit accessibility at a known slot. The test set was previously inspected. No downstream generation was measured.

## 024 · 2026-12-26 · Experiment 2 prepared, results pending

Can a linear classifier recover the middle result digit more accurately from Dream and LLaDA together than from the best single model? Reuse cache 519481 at prefix 0, fully masked slot 45, and the exact 800/200/200 split from 525414. No model inference is required.

1. Fit ten-class probes on all 28 × 32 layer pairs twice, once raw and once standardized using training statistics. Use full-batch SGD, seed 42, learning rate 0.001, ten checkpoints through 10,000 epochs. Select by validation cross-entropy and save selection.json before evaluating test predictions.
2. Compare with single layers, equal probability averaging (both independently selected and using the joint pair), and each model's two best standalone layers combined. Match feature counts at 7,168 by sampling 3,584 LLaDA coordinates per layer with a fixed seed. This controls width but the within-model pairs have a smaller search budget.
3. Refit on 1,000 examples. Primary comparison is test accuracy of the selected joint probe versus the selected standalone probe. Report fixes, breaks, paired bootstrap intervals with 10,000 resamples and exact McNemar tests. Secondary comparisons are unadjusted. This previously inspected test set makes findings exploratory. Digit recovery alone cannot establish better decoding.
4. Review validation CSVs and PNGs for broad gains, then inspect summary.json and predictions.npz in `/home/juan.guevara/naruto/dllm-linear-probe/.logs/linear_probe/<job_id>/`. Record job ID, runtime and results here.

CPU checks found rounding differences with fused SGD updates. Separating gradient computation and update passed the independent SGD comparison. Synthetic grid selection including test perturbations, split rejection and paired statistics passed with plotting isolated. A separate synthetic 896-row CSV produced a PNG. Repeated login-node checks intermittently exited 137. Plotting now runs separately after training. No GPU runs submitted. Four hours is a provisional ceiling.

Configuration lives at `/home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/conf/complementarity.conf`. User submission from the worktree follows.

```bash
cd /home/juan.guevara/naruto/dllm-linear-probe
mkdir -p .logs
sbatch /home/juan.guevara/naruto/dllm-linear-probe/scripts/linear_probe/slurms/complementarity.slurm.sh
```

## 025 · 2026-12-27 · Cross-worktree review of all ensemble evidence

CPU-only re-analysis of saved samples. No GPU or Slurm command ran. The splits below are post hoc and exploratory. Fixes/breaks are paired by question, p is the exact two-sided McNemar test, unadjusted. C(L) and C(D) are CTCA projection with LLaDA or Dream as master, from `/home/juan.guevara/naruto/dllm-epiplexity/.logs/`.

| Task | Comparison | Correct | Fixes / breaks | p | Reading |
|---|---|---:|---:|---:|---|
| HumanEval | C(L) 451585 vs Dream 448915 | 59 vs 44 of 164 | 24 / 9 | .014 | Looks like a gain |
| HumanEval | C(L) 451585 vs LLaDA with begin suppression 466207 | 59 vs 56 of 164 | 18 / 15 | .73 | Most of the gain is matched by preventing LLaDA's early stop |
| MATH500, Math-Verify | C(L) 452344 vs Dream 448829 | 162 vs 114 of 500 | 87 / 39 | 2.3e-5 | Suppression control missing |
| MATH500, Math-Verify | C(L) vs LLaDA 448925, LLaDA answer at least 300 characters | 122 vs 91 of 435 | 59 / 28 | .0012 | Part of the gain remains on longer LLaDA answers |
| MBPP | C(L) 465972 vs Dream 465971 | 141 vs 229 of 500 | 33 / 121 | 5e-13 | Harm |
| MBPP | C(D) 470123 vs Dream 465971 | 187 vs 229 of 500 | 39 / 81 | 1.6e-4 | Harm |
| GSM8K, 5-shot, 64 steps | C(D) 446636 vs LLaDA 437570 | 872 vs 893 of 1,319 | 189 / 210 | .32 | No gain |

- **Missing baselines.** The highest GSM8K ensemble scores, 76.5% (486451) and 75.6% (486188), use zero shots, 256 steps and block 16. No standalone result with those settings was found in the dllm-epiplexity logs. They cannot be interpreted yet.
- **Headroom.** Either-model oracle versus best single was 81.6 vs 67.7 on GSM8K, 35.8 vs 22.8 on MATH500 (Math-Verify), 51.6 vs 45.8 on MBPP, and 41.5 vs 34.2 on HumanEval with suppression. For the two LLaDA checkpoints on GSM8K, A16 or B16 solved 1,071, while one checkpoint under two block sizes solved 1,044 (A) and 1,046 (B). Most of that union is available without a second checkpoint.
- **Joint successes lost.** C(L) and C(D) lost 151 and 119 of 644 on GSM8K, and 50 and 20 of 108 on MBPP.
- **Possible end-token defect.** In `/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/projection.py`, special tokens are excluded from exact matching, so Dream's end tokens go through the embedding-similarity fallback instead of an explicit map to LLaDA's end tokens. C(L) outputs contain Chinese characters on 77 GSM8K, 54 MBPP, 28 HumanEval and 89 MATH500 prompts, versus zero for either standalone. The causal link is untested. Loading the projection table on the login node was killed (exit 137).
- **Probe.** At prefix 0 the best saved probes were both right on 133, Dream only 14, LLaDA only 45, neither 8. Averaging raised log loss from .381 to .463 (gain interval −.141 to −.021 nats). At prefixes 25, 26 and 45 LLaDA's own digit head is already at 100%, so this task has little room to show complementarity.

**Next step.** Run the matched GSM8K baselines and the MATH500 suppression baseline before new fusion methods. Results pending.

## 026 · 2026-12-27 · Experiment 2 incomplete, job 527796

The job was cancelled at its time limit after about 40 minutes, with 864 of 896 raw pairs saved and no standardized pass, selection or test evaluation. The best saved raw pair was Dream 25 with LLaDA 32, validation loss .477 and accuracy 85.5% on 200 questions. The best single probe in 525414 had loss .553 (LLaDA 32, raw). The pair was the best of 864 on the same validation questions, so this is a hint and not evidence of complementarity. A rerun needs roughly 90 minutes plus refitting, so use at least the script's four-hour limit. The script does not resume.

## 027 · 2026-12-28 · Experiment 2 complete, job 527185

Finished in 82 minutes, A100 40 GB, with raw and standardized grids, selection and test evaluation. This supersedes the partial job in 026. The preselected joint probe (standardized Dream 22 + LLaDA 32) scored 90.5% against 89.0% for the best single probe (raw LLaDA 32) on 200 test questions. Fixes/breaks 11/8, difference +1.5 points, 95% interval -3 to +6, McNemar p=.65. Log loss was .349 vs .381. No accuracy gain is shown. It beat the standardized LLaDA 31+32 pair by 7 points (20/6, p=.009, unadjusted), but that pair scored below LLaDA 32 alone, so this does not show complementarity.

## 028 · 2026-12-28 · Cross-check result, job 531938

The propose and cross-check gate failed on all four tasks. Details are in `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/README.md`, entries 005 to 007. Entry 025's MATH500 comparison with Dream needs a caveat. Dream wrote under 40 characters on 444 of 500 questions, so the 162 vs 114 gap mixes fusion with the effect of writing out reasoning.

## 029 · 2026-12-28 · MATH500 with five shared examples, prepared

Job files are in `/home/juan.guevara/naruto/dllm-crosscheck/scripts/crosscheck/`. Settings and the decision rule are in entry 008 of `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/README.md`. Not submitted. Results pending.

## 030 · 2026-12-28 · Agreement works better than score-based checking

MATH500 jobs 535533 and 535534 are queued. A post hoc look at saved GSM8K answers found that voting across LLaDA, Dream and fusion gets 1,021 of 1,319 against 934 for LLaDA. Voting among LLaDA-only runs gets 1,007, so most of the gain is not yet attributable to a second model. Details and caveats are in entry 009 of `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/README.md`.

## 031 · 2026-12-28 · Agreement ensemble test, prepared

GSM8K jobs will compare LLaDA-only voting with LLaDA and Dream voting at four runs each. The method, fixed decision rule, limits and commands are in `/home/juan.guevara/naruto/dllm-crosscheck/experiments/agreement/README.md`. Not submitted. Results pending.

## 032 · 2026-12-28 · Dream with five examples matches zero-shot fusion on MATH500

Dream alone, job 535533, scores 164 of 500 with Math-Verify, up from 114. Zero-shot LLaDA-led fusion scored 162. The earlier MATH500 fusion gain in entry 025 is therefore not evidence that two models are needed. LLaDA (535534) and the GSM8K votes (535588, 535589) are still running. Details are in entry 011 of `/home/juan.guevara/naruto/dllm-crosscheck/experiments/crosscheck/README.md`.

## 033 · 2026-12-28 · Fusion works as a referee, not as an author

On saved GSM8K answers LLaDA-led fusion fixed 176 and broke 243 when it wrote every answer. Used only to settle questions where LLaDA and Dream disagree, it fixed 96 and broke 11. Fixes exceeded breaks on MATH500, MBPP and HumanEval too, though the code gains are not statistically clear. A plain LLaDA rerun refereed equally well, so the value of a second model is still open. A test on 800 unused questions is prepared and not submitted. Method, limits, decision rule and commands are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/referee/README.md`.

## 034 · 2026-12-28 · Conversion test built, not run

When LLaDA and Dream disagree, part of each draft and its final answer are hidden and the other model refills it. The draft that makes the other model change its answer wins. Method, fixed decision rule and commands are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/conversion/README.md`. Results are pending.

## 035 · 2026-12-29 · Conversion test extended to MATH500, MBPP and HumanEval, not run

Mixed LLaDA and Dream voting did not beat LLaDA-only voting on GSM8K (1,054 against 1,057 of 1,319, `/home/juan.guevara/naruto/dllm-crosscheck/experiments/agreement/README.md`, entry 004). The conversion test is the remaining check of whether the second model adds anything. It now also covers MATH500 (answers compared with Math-Verify), MBPP and HumanEval (programs compared by their outputs on the prompt examples). Checks on saved answers passed. Rules, settings, limits and commands are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/conversion/README.md`. Results are pending.

## 036 · 2026-12-31 · Conversion test failed on GSM8K

The conversion test got 1,050 of 1,319 on GSM8K, against 1,063 for plain reruns and 1,051 when each model refills its own draft (job 537560). Both parts of the fixed rule failed. MATH500 and HumanEval refills finished with small, unclear differences from self-refilling. MBPP ran out of memory and must be resumed. Details are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/conversion/README.md`, entries 012 to 014.

## 037 · 2026-12-31 · Order experiment built

New question: does averaging two diffusion models fail because it also changes where they write next? The test averages LLaDA-8B and LLaDA-1.5 strictly left to right and in free order, on GSM8K and HumanEval. Code and 18 tests are done. No GPU run has started. Saved four-token runs point against the idea: on the same 475 questions, fusion lost 11 shared right answers at block 256 and 30 at block 16. The reasoning, rule and commands are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/order_fusion/README.md`.

## 038 · 2027-01-01 · MBPP conversion finished, order jobs failed on a faulty node

MBPP conversion got 242 of 500, against 229 for Dream alone and 243 with self-refilling (job 548818). The five order jobs failed on gpu-32 before loading a model and must be submitted again. Details are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/conversion/README.md` (entry 017) and `/home/juan.guevara/naruto/dllm-linear-probe/experiments/order_fusion/README.md` (entry 005).

## 039 · 2027-01-01 · Handoff to another account

The order experiment no longer depends on paths of this account. The state, setup and next steps are in `/home/juan.guevara/naruto/dllm-linear-probe/experiments/HANDOFF.md`.
