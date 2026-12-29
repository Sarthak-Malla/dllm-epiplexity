# SA-CTCA implementation plan

**Next up is Stage 06.** Build the exact-text, coverage-weighted system (C4) in small, independently testable changes. The first end-to-end target is a deterministic three-step toy decode. The first real-model target is a short trace in each master direction. Full benchmarks follow correctness and profiling.

The plan targets `dllm-ensemble` at `b986c2a`. The [design overview](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/README.md) defines the method. The [acceptance specification](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/09_full_design_test_spec.md) defines the tests. Stage numbers track engineering work, G numbers track acceptance, and C numbers identify experimental configurations.

## Work queue

| Stage | Deliverable | Evidence required to close | Status |
|---|---|---|---|
| [00 · Baseline](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_baseline.md) | Reproducible controls and agreed input contract | [b986c2a · traces and settings](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_evidence.md) | Complete |
| [01 · Native predictions](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/01_native_rows.md) | Per-example mask mapping and legal regions | [A–C, G0 · results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/01_evidence.md) | Complete |
| [02 · Candidates](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/02_candidates.md) | Bounded bidirectional exact matches | [D–E · results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/02_evidence.md) | Complete |
| [03 · Alignment](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/03_alignment.md) | Deterministic non-overlapping path with gaps | [F, G1 · results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/03_evidence.md) | Complete |
| [04 · Fusion](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/04_fusion.md) | Coverage and sparse master marginals | [G–H, G2 · results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/04_evidence.md) | Complete |
| [05 · Sampler](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/05_sampler.md) | Opt-in C1–C4 path through actual decoding entry points | [I–J, G3 · results](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/05_evidence.md) | Complete |
| [06 · Integration](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/06_integration.md) | Both real master assignments, regression and cost profile | [K–L, G4 · evidence](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/06_evidence.md) | Long-canvas profile complete. BF16 parity and phase timings open |
| [07 · Evaluation](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/07_evaluation.md) | Paired task results and mechanism analysis | N, G6 | Five GSM8K arms complete. Dream C4 reconstruction failure |
| [Optional extensions](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/08_extensions.md) | Individually enabled follow-ups after C4 | Applicable M checks, G5 | Disabled |

## How to follow the plan

1. Work through 00–07 in order. Add the focused tests with each change. Stage 02–04 algorithms can also be developed against synthetic rows while waiting for real tokenizer fixtures. Keep any dependent gate open until its evidence exists.
2. At each handoff update the table with status, revision and an absolute link to the evidence. For each applicable test ID record fixture/model revision, configuration, seed, expected and observed values, runtime and pass/fail/blocked status. Explain exclusions. A blocked check keeps its gate open.
3. Use section O of the specification as the debug contract throughout. Use section P for final sign-off. Keep large traces with experiment artifacts and link them here. Distinguish correctness (G0–G4), optional features (G5) and measured effects (G6).
4. If a regression appears, reproduce the first divergent step from the same inputs and isolate it before scaling up. Retain C0 as the default comparison throughout.

## Proposed configuration

Use `ctca_enabled=true` and `ctca_commitment_mode=projection` for master-controlled decoding. Add a separate `ctca_alignment` choice of `legacy` (default), `c1`, `c2`, `c3` or `c4`. This keeps the choice of span alignment independent of the legacy relative-anchor backend. Expose the switch once the connected path works in Stage 05.

Use the top 32 lexical tokens at each active position in both models for candidate search. Retain original probabilities and full native lookup for counterpart scoring. The position limit is independent of legacy projection fan-out and the scheduled commitment count. Start C4 with maximum length 3 on each side, beam 16 per start and length, band ±3, threshold 0.5, zero gap and shift penalties, binary acceptance, static equal weights and independent greedy top-K. Recompute every round within the active block. Tune on held-out data and record the resolved configuration.

[Worktree instructions](/home/juan.guevara/naruto/dllm-epiplexity/AGENTS.md) apply. Run lightweight tests in the `dllm` environment. Keep intensive runs on allocated compute and leave Slurm submission to the user.
