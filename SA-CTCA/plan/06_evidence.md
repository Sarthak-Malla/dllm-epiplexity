# Stage 06 · Integration evidence and GPU pilot

**G4 remains open.** The real-checkpoint pilot, long-canvas profile and top-k phase measurements are complete. The LLaDA-master batch comparison passed in FP32 and differed in BF16. The Dream-master GSM8K run exposed a reconstruction failure, and the task-run resource gate remains open. [GSM8K results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/07_evaluation.md)

## Pilot job 500648

Both master assignments completed the C0 and C4 inference cases, including arithmetic, code, and reasoning prompts. Same-batch repeatability and zero-weight versus standalone matched exactly in both directions. Dream also matched between singleton and batch. The LLaDA-master singleton and batch produced the same eight token IDs. In round 3, both committed position 5, and the singleton also committed position 1 while the batch committed position 3 (one-based). This strict comparison caused exit code 1. The saved traces show small differences in coverage and effective weights before the divergence, but they lack the position scores needed to attribute the swap to the confidence cutoff. [Job results](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-500648.jsonl)

| Master | C0 warmed generation | C4 warmed generation |
|---|---:|---:|
| LLaDA | 0.260 s | 0.956 s |
| Dream | 0.257 s | 0.873 s |

These are single 8-slot profile samples.

## Focused job 500689

The LLaDA-master comparison reproduced the round-3 swap with identical final IDs. The fused scores at one-based positions 1 and 3 were 0.977701 and 0.977311 in the singleton, versus 0.975734 and 0.978090 in the batch. The native master scores differed before fusion by up to 0.032265 in round 1 on the same generation state. The data establish batch-dependent scores and a flipped confidence ranking. The current results do not isolate the effects of padding, batch size, and arithmetic precision. [Focused job results](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-500689.jsonl)

The focused mode now reports exact-output and exact-commit comparisons in JSONL and stdout for both the mixed-length batch and a batch of repeated copies of the original prompt. It finishes successfully when those diagnostic runs complete, while recording any parity mismatch. An inference error still fails the job. The full validation run retains its exact parity requirement and K09 remains open.

To probe precision, run `sbatch scripts/tse/ctca/sa_ctca_stage06_slurm.sh --batch-check-only a --dtype float32`. Omit `--dtype float32` to collect the same-length control in BF16. Both diagnostic runs skip legacy initialization.

## FP32 diagnostic job 500699

Slurm reported `COMPLETED` with exit code 0. The original prompt had identical output IDs and exactly the same four rounds of commitments when run alone, in the mixed-length batch, and in the same-length batch of repeated prompts. Peak values below are the largest absolute score differences from the singleton across all active positions and all four rounds. [Job results](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-500699.jsonl)

| FP32 comparison | Max native confidence difference | Max fused confidence difference | Output IDs and commitments |
|---|---:|---:|---|
| Mixed-length batch | 4.68e-6 | 4.47e-6 | Exact |
| Same-length batch | 4.41e-6 | 4.41e-6 | Exact |

The corresponding BF16 mixed-length run reached a 0.0323 confidence difference on the shared initial state and changed the round-three ranking. The FP32 result supports precision sensitivity for this fixture. The FP32 mixed-length sample peaked at approximately 30.0 and 28.6 GiB allocated on the two GPUs, which applies to this eight-slot pilot. K09 records an FP32 pass for this fixture and the BF16 commitment mismatch.

## Verified locally

- The [tokenizer report](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/06_tokenizers.jsonl) pins both revisions and contains the exact UTF-8 bytes and native IDs for eight fixtures. The tests checked both reconstruction directions using native chat prompts. The ` naïve` and ` Müller` fixtures exercise expansion in opposite directions. The guard also rejected real-tokenizer canvases expanded beyond the configured context limits of 131,072 for Dream and 4,096 for LLaDA. These checks used cached tokenizer and config files.
- Dream's [generation code](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/dream/models/generation_utils.py:413) uses a preceding-position logit shift. The pilot checks extracted native probabilities against actual raw forward outputs. The same check passed with position-sensitive stub models in both master assignments.
- The diagnostic harness passed on synthetic two-example batches in both directions, covering forward counts, equal remaining mask counts, normalized rows, contiguous non-overlapping paths, gap preservation and exact scheduled commitments. The combined CPU suite passed 203/203. All four frozen Stage 00 replays matched exactly.
- Span traces now include master-only commits and positions whose top token changed under fusion on the same canvas.

The single-thread CPU sensitivity run used a repeated two-token distribution, two identical toy tokenizers and the default search bounds. Each row below is one invocation on synthetic data. Candidate counts include all admitted edge groups before DP.

| Slots | Regions | Candidate edges | Search (s) | Alignment (s) | Fusion (s) |
|---:|---:|---:|---:|---:|---:|
| 256 | 1 | 5,319 | 0.406 | 0.067 | 0.024 |
| 512 | 1 | 10,695 | 0.990 | 0.140 | 0.046 |
| 768 | 1 | 16,071 | 1.480 | 0.208 | 0.068 |
| 768 | 96 | 10,656 | 0.898 | 0.130 | 0.076 |

The peak process RSS was 879,064 KiB across the sequence, including imports and allocations from preceding cases. The sample supports L02–L04 at toy vocabulary size. Real-vocabulary cost, device memory, per-phase C0/C4 comparisons and target resource limits require the GPU pilot.

## Run the pilot on the cluster

The [validation runner](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/validate_real.py) loads pinned cached snapshots once, runs both master assignments, and writes JSONL records as cases finish. The pilot includes arithmetic, code and reasoning prompts, C0 and C4 replays, single versus batch comparison and a zero-weight standalone control. The profiled runs use warm-up and disable summary tracing for both modes. Set `TSE_TIMERS=1` for phase timings in the side log. This setting synchronizes both devices at phase boundaries, so use the default setting for uninstrumented throughput measurements.

The [Stage 06 Slurm script](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/ctca/sa_ctca_stage06_slurm.sh) uses the `long` partition and `gpu-12` QoS. Pilot job 500648 excluded `gpu-15,gpu-21,gpu-38`. Submit it from the login shell.

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
mkdir -p .logs
sbatch scripts/tse/ctca/sa_ctca_stage06_slurm.sh
```

## Full-size resource profile

Job 500990 completed in 15 minutes 28 seconds on two A100 40 GB GPUs. All six comparisons completed both timed repeats with four forward rounds per model. C0 and C4 had the same native input lengths within each matched case. Times are medians excluding warm-ups and initialization. Memory is the largest peak allocated on either GPU across the timed repeats. [Profile results](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-500990.jsonl)

| Master | Slots | C0 time (s) | C4 time (s) | C4/C0 runtime | C0 peak (GiB) | C4 peak (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| LLaDA | 256 | 0.716 | 12.274 | 17.14× | 16.45 | 16.03 |
| LLaDA | 512 | 1.560 | 25.623 | 16.42× | 17.90 | 17.05 |
| LLaDA | 768 | 2.800 | 35.178 | 12.56× | 19.35 | 18.08 |
| Dream | 256 | 0.570 | 9.675 | 16.96× | 16.46 | 15.97 |
| Dream | 512 | 1.150 | 19.482 | 16.94× | 17.93 | 16.95 |
| Dream | 768 | 2.052 | 27.731 | 13.51× | 19.40 | 17.94 |

C4 used less peak allocated GPU memory in all six cases. It took 12.6–17.1× as long during warmed decoding. Legacy startup took 431.7 seconds over both master assignments and C4 startup took under 0.02 seconds. This job measured end-to-end runtime with phase timers disabled, so it cannot assign the measured overhead to individual phases. The profile used a single arithmetic prompt and four rounds. Task schedules and batch sizes still need a separate resource estimate.

### Reproduce the profile

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
sbatch scripts/tse/ctca/sa_ctca_stage06_slurm.sh --profile-only
```

This runs BF16 C0 and C4 with both master assignments, one prompt, 256/512/768 slots, and four scheduled rounds per run. Each size gets an exact-shape warm-up for each mode and two timed repeats in alternating order. The probe measures long canvases at a fixed forward budget before using the task-level denoising schedules in Stage 07. The normal strict batch gate remains available in the full validation runner.

The JSONL output includes absolute elapsed times, actual rounds, native input shapes, throughput, initialization time, and per-device peak allocated and reserved memory. Reserved memory includes allocator blocks retained from preceding runs. The `profile_summary` records medians and a C4/C0 wall-time ratio when both modes complete all repeats at the requested round count. For synchronized phase timings, submit a separate `TSE_TIMERS=1 sbatch ... --profile-only` run. Set resource limits for the subsequent task runs from the measured results. L09 currently reports candidate counts, length rejections, path fallback and invalid evidence reasons. A full per-rejection breakdown remains open.

## Top-10 seed comparison

Job 501175 timed out on `gpu-55` during LLaDA checkpoint loading. At 26 minutes 29 seconds it had loaded five of six LLaDA shards. The JSONL contains startup and tokenizer records, with no timed samples or alignment comparisons. The retry below adds `gpu-55` to the existing exclusions. [Job error log](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-501175.err)

```bash
cd /home/juan.guevara/naruto/dllm-epiplexity
sbatch --partition=cscc-gpu-p --qos=cscc-gpu-qos --time=00:30:00 \
  --exclude=gpu-06,gpu-15,gpu-21,gpu-38,gpu-55 \
  scripts/tse/ctca/sa_ctca_stage06_slurm.sh --compare-top-k 10
```

This compares C4 top-10 against C4 top-32 at 256 and 768 slots in both master directions. The beam, span length, band, weights, prompt and four-round budget match. Each arm warms up at the measured size and runs twice with timers disabled. A separate traced run per arm enables synchronized phase timers in stdout. The JSONL `profile_summary` records the latency ratio with matched forward counts. Its `search_comparison` records candidate counts, matched positions, arities and effective weights on the shared initial canvas, plus commitment and output parity across the full trace. Divergent commitments may produce different states in later rounds. This probe measures cost and alignment differences on the pilot prompt. Task quality still requires the benchmark comparison.

### Completed comparison

Job 502046 completed all four comparisons with matched forward counts. These are warmed medians from two repeats. [JSONL results](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-502046.jsonl) · [Phase timers](/home/juan.guevara/naruto/dllm-epiplexity/.logs/sa-ctca-stage06-502046.out)

| Master | Slots | Top-32 (s) | Top-10 (s) | Runtime reduction |
|---|---:|---:|---:|---:|
| LLaDA | 256 | 11.00 | 7.71 | 29.9% |
| LLaDA | 768 | 33.53 | 24.08 | 28.2% |
| Dream | 256 | 9.75 | 6.83 | 29.9% |
| Dream | 768 | 28.28 | 19.23 | 32.0% |

Candidate discovery accounted for roughly 87–89% of top-32 wall time in the separate instrumented traces. For example, at 768 slots LLaDA-master search fell from 30.30 to 21.14 seconds and Dream-master search fell from 25.49 to 17.03 seconds. Peak allocated GPU memory was nearly identical between cutoffs.

The final token IDs and the set of position/token commitments in each round were identical in all four traced comparisons. At 768 slots with LLaDA master, the final round listed the same commitments in a different order. The initial alignment matched one position at 256 slots and two at 768 for both cutoffs. These observations apply to the single profiled prompt. Top-10 task accuracy has yet to be measured.
