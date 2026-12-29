# Stage 05 · Sampler integration evidence

The [CTCA sampler](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca_sampler.py) supports C1–C4 through the same decoding loop as legacy CTCA. Each span round runs one native forward per model, discovers and aligns candidates in the current block, fuses the chosen spans, and passes the fused master rows to the existing confidence and commitment code. The auxiliary view is rebuilt from master commitments. Span modes skip legacy embedding projection and overlap matrices.

| Mode | Alignment | Auxiliary weight |
|---|---|---|
| C1 | Exact same-index one-token edges | Fixed |
| C2 | Greedy same-start span edges | Fixed |
| C3 | Banded dynamic programming with gaps | Fixed |
| C4 | Banded dynamic programming with gaps | Coverage-weighted |

## Running a span variant

Use `ctca_alignment=c4,ctca_enabled=true,ctca_commitment_mode=projection` alongside the existing paired-model evaluation arguments. Smoke uses `--ctca --ctca-alignment c4 --selection-mode tse`. In either launcher config, set `ctca_alignment=c4`. Optional settings use `ctca_span_` names in evaluation and launcher configs, with the corresponding hyphenated `--ctca-span-*` smoke flags. The supported suffixes are `top_k`, `max_length`, `beam`, `band`, `threshold`, `master_gap`, `auxiliary_gap`, and `shift_penalty`. The default per-position seed cap is 32. C1 fixes band to zero and maximum length to one. C2 fixes band to zero.

For targeted JSONL tracing use `ctca_trace_path` and `ctca_trace_doc_id` with evaluation. Smoke prints JSON summary records. Each span record includes scheduled counts, active positions, invalid auxiliary positions, region starts, matches and gaps, per-match weights and coverage, and committed IDs. Match coordinates are relative to their region. Committed positions are relative to the master generation. Dense legacy distribution capture is rejected for span modes.

## Verification

The [saved traces](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/05_traces.jsonl) cover each variant with both master assignments and model-A weight 0.7. For each trace both models made three forward calls with unresolved counts 3, 2, 1 before the final commitment. Each variant committed slots 2, 1, 3 in one-based order. For the LLaDA-role master, one commitment of ` playing` expanded to two committed pieces in the rebuilt Dream-role view.

The [CPU tests](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_span_sampler.py) also exercised off-index alignment, lexical no-match and invalid auxiliary cases, zero-weight equivalence to standalone sampling, suppression, EOS decoding, padding, block eligibility, random schedules, deterministic replay, the smoke option parser, and a real evaluation harness call with model/tokenizer doubles. The [2,2,1] count test injected that schedule to verify selection and exact writes. The existing linear scheduler emitted [2,1,2] for five masks over three requested rounds on this fixture.

All 203 CPU tests passed, including 27 Stage 05 cases. All four frozen Stage 00 replays matched exactly and both launcher scripts passed Bash syntax checks. Real-checkpoint inference and profiling belong to Stage 06.
