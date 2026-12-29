# 07 · Measure whether span alignment helps

**Entry** — C4 correctness evidence, both master directions and pilot costs. **Output** — Paired comparison, mechanism audit and cost report.

## First accuracy pilot

Run C0 and C4 with both master assignments on the first 16 GSM8K test examples. Use the established 256 generated tokens, 64 steps, 16-token blocks, five demonstrations and flexible-extract exact match. Batch size one is deliberate because the Stage 06 BF16 probe found a batch-dependent commitment order. Use the paired sample IDs and prediction logs to verify scoring, inspect disagreements, and estimate the task runtime before scaling. Keep these smoke results out of hyperparameter selection.

The initial C4 arm uses top-32 seeds so this pilot can run independently of the top-10 comparison. A later pilot can use `SA_CTCA_PILOT_TOP_K=10` with the same examples and settings. The [CSCC Slurm launcher](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/ctca/sa_ctca_gsm8k_pilot_slurm.sh) keeps the run artifacts local.

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
mkdir -p .logs
sbatch scripts/tse/ctca/sa_ctca_gsm8k_pilot_slurm.sh
```

### Pilot results

Array 501190 produced result and sample files for all four arms. Each evaluated document IDs 0–15. The prompt hashes matched for every C0/C4 pair within each master role.

| Master | C0 correct | C4 top-32 correct | C4 gains / losses | C0 / C4 evaluation time |
|---|---:|---:|---:|---:|
| LLaDA | 7/16 | 8/16 | 2 / 1 | 227 / 427 s |
| Dream | 8/16 | 9/16 | 2 / 1 | 211 / 402 s |

LLaDA-master C4 gained document IDs 9 and 11 and lost 4. Dream-master C4 gained 5 and 6 and lost 14. These are flexible-extract exact-match results from a limited batch-size-one pilot. The evaluation times come from the harness and are distinct from the warmed four-round GPU profile in Stage 06. [LLaDA C0](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k-pilot-501190_0.out) · [Dream C0](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k-pilot-501190_1.out) · [LLaDA C4](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k-pilot-501190_2.out) · [Dream C4](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k-pilot-501190_3.out)

## Paired 128-question evaluation

The manifest fixes 128 IDs sampled without replacement from GSM8K test IDs 16–1318 using Python's random generator with seed 20261218. IDs are sorted to match the evaluator's sample order. The cached test split contains 1,319 examples, and every selected ID was checked locally. All six arms use the same five demonstrations, BF16, batch size one, 256 generated slots, 64 steps and 16-slot blocks. C4 uses top-32 seeds. [Sample manifest](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/sa_ctca_gsm8k_128_samples.json)

Submit the four ensemble arms with two GPUs each and the two standalone controls with one GPU each. The ensemble array maps slots 0–3 to LLaDA C0, Dream C0, LLaDA C4 and Dream C4. Standalone slots 0–1 map to LLaDA and Dream. Each arm saves aggregate metrics and samples under `.logs/sa-ctca-gsm8k128-<array-id>/<arm>/`. [Slurm launcher](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/ctca/sa_ctca_gsm8k_128_slurm.sh)

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
mkdir -p .logs
sbatch scripts/tse/ctca/sa_ctca_gsm8k_128_slurm.sh
sbatch --array=0-1 --gres=gpu:1 --mem=64G scripts/tse/ctca/sa_ctca_gsm8k_128_slurm.sh standalone
```

After both arrays finish, pass the ensemble and standalone array IDs in that order to the report command. The report checks all 128 IDs and same-master prompt and target hashes, then computes paired gains and losses, bootstrap intervals, exact McNemar p-values, and evaluation times. [Analysis script](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/analyze_gsm8k_128.py)

```bash
python SA-CTCA/plan/analyze_gsm8k_128.py ENSEMBLE_ARRAY_ID STANDALONE_ARRAY_ID
```

### Results from arrays 502062 and 502057

Five arms wrote all 128 scores. Each complete arm used the manifest IDs and the same document and target hashes. Within each master role, prompt hashes agreed across the completed arms. [Ensemble artifacts](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k128-502062) · [Standalone artifacts](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k128-502057)

| Master | Standalone correct | C0 correct | C4 top-32 correct |
|---|---:|---:|---:|
| LLaDA | 94/128 | 81/128 | 84/128 |
| Dream | 82/128 | 83/128 | Incomplete |

With LLaDA master, C4 gained 22 answers and lost 19 against C0. The paired change was +2.34 percentage points, with a 95% bootstrap interval of −7.81 to +12.50 points and exact McNemar p=0.755. Against standalone LLaDA it gained 7 answers and lost 17, a change of −7.81 points. LLaDA-master C4 took 56.9 minutes of evaluation time versus 19.1 for C0 and 10.5 for standalone LLaDA.

Dream-master C4 stopped after 52 completed requests with `Committed run failed lossless auxiliary reconstruction`. The run wrote no scored sample artifact for that arm. The error text does not identify the committed run, document, or cause within the lossless check. Manifest order puts document 587 at the next request, so it is the candidate for a targeted reproduction. The full six-arm report requires a completed Dream-master C4 run. [Dream C4 error log](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-gsm8k128-502062_3.err)

The top-10 timing job measured a 28–32% runtime reduction with the same per-round committed position/token sets on its pilot prompt. This GSM8K evaluation used top-32 throughout. [Top-10 comparison](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/06_evidence.md)

## Experiment order

- [ ] Build a controlled alignment set from known clean strings and actual tokenizer byte boundaries. Mask regions, measure recovered correspondences and inspect gaps. Compare tiny exhaustive search with bounded search. Audit sampled matches by denoising stage in free generation separately.
- [ ] On held-out development examples, test each proposal direction alone and together. Sweep seed count, span length, beam width, band and threshold. Compare greedy and DP with identical candidate sets and weights to isolate the solver. Check the impact of block restrictions. Freeze settings, seeds, hardware budget and evaluator versions before full evaluation.
- [ ] Run both standalone checkpoints and C0–C4 with paired example IDs. Evaluate each ensemble with LLaDA master and Dream master. Check outputs and metric extraction on known fixtures before scaling up. Use separate run IDs per task, master, variant and seed.

| Variant | Selected matches | Auxiliary weight | Comparison |
|---|---|---|---|
| C0 | Current CTCA projection | Existing static rule | Direct baseline |
| C1 | Same-index exact 1:1 only | Fixed on valid matches | Exact-only control |
| C2 | Same-start bidirectional spans, greedy non-overlap | Fixed | C2 vs C1 tests composition |
| C3 | Shifted candidates and monotonic DP with gaps | Fixed | C3 vs C2 tests spatial search and alignment |
| C4 | Same proposals, rewards and solver as C3 | Coverage-aware | C4 vs C3 tests weighting |

Use master-only gaps and common validity checks in C1–C4. For C3 versus C4 compare the selected path on the **same input state**. Later generated states can diverge.

## Matched local settings

| Task | New tokens / steps / block | Shots / batch | Metric |
|---|---|---|---|
| GSM8K | 256 / 64 / 16 | 5 / 16 | Flexible-extract exact match |
| HumanEval | 768 / 384 / 768 | 0 / 4 | Pass@1 |
| MATH500 | 512 / 256 / 512 | 0 / 4 | Corrected exact match and Math-Verify |

Use the GSM8K [LLaDA](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_gsm8k_llada_master.conf) and [Dream](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_gsm8k_dream_master.conf) configurations inheriting the [greedy settings](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_gsm8k_greedy.conf). The separate top-32 runs use zero shots and 256 steps. For [full projection](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_benchmark_full_projection.conf), inspect inherited [pilot task mapping](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_benchmark_pilot.conf) and [full overrides](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/configs/ctca_benchmark_full_baseline.conf). Array slots 0/1 select HumanEval and 4/5 select MATH500. Verify resolved task, split, limit, prompt, suppression, EOS, generation arguments and batch settings for each arm.

## Decision and reporting

- [ ] Save per-example predictions, correctness and paired uncertainty intervals for each master and benchmark. Compare C4 with C0 and each standalone. Link stage-specific evidence for H1–H4, including changes to tokens and commitment positions, coverage, failure cases, time and memory.
- [ ] Investigate the GSM8K deficit and whether HumanEval and MATH500 gains persist. Use [reported scores](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/08_sources_and_design_decisions.md) as context. Attribute gains to span alignment only if controlled comparisons support that explanation.
- [ ] If results are flat or worse, distinguish low coverage, accidental matches, harmful corrections, coherence loss and cost using traces. Report uncertainty and unresolved causes. Choose follow-ups from [optional experiments](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/08_extensions.md) based on observed failures.

**Exit · G6** — [N01–N13](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/09_full_design_test_spec.md) have evidence or a documented status, including the status of optional runs. A negative result can complete the study. Accuracy improvements require measured support.
