# 00 · Capture the reference behavior

**Complete** — [Results and replay command](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_evidence.md)

**Entry** — Main worktree at a recorded revision. **Output** — Repeatable inputs and traces for comparing changes.

- [x] Inspect [sampler](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca_sampler.py), [loader](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/loader.py), [evaluation](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/eval.py) and [smoke](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tse/smoke.py). Record the resolved master, auxiliary, tokenizer revisions, mask and special IDs, prompt templates, temperatures, suppression, scheduler, dtype and devices. Compare against the [reported protocol](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/07_evaluation_and_tests.md).
- [x] Run the existing CPU regression suite below. Reuse the small model/tokenizer doubles in [sampler tests](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_sampler.py). Record any pre-existing failures separately.
- [x] Capture deterministic C0 cases with both master assignments, unequal prompts, a batch with padding, an expanding committed run and more than one block. Save initial prompts, active rows, selected positions and IDs, canvas after each step, forward counts and final output. Capture a standalone control with matching filtering. Keep fixed inputs for later replay.
- [x] Inspect [transfer counts](/home/juan.guevara/naruto/dllm-epiplexity/dllm/core/samplers/utils.py). The sampler rounds steps per block up, then the scheduler compacts zero counts and pads across the batch. Record actual per-block count matrices and calls. Treat each emitted column as a prediction round, including zero writes for padded examples. For strict fixed-T comparisons require the realized round count to equal T. Flag mismatches before interpreting results.
- [x] Pin the baseline task configurations in [Stage 07](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/07_evaluation.md). Record the deliberate difference between C0 first-piece lookahead across blocks and the active-block restriction for C1–C4.

From `/home/juan.guevara/naruto/dllm-epiplexity/` in the project environment, use this regression set again after sampler changes.

```bash
python -m pytest -q \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_sampler.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_union_sampler.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_tse_components.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_tse_fusion.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_tse_loader.py \
  /home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_tse_eval.py
```

**Exit** — A second deterministic replay reproduces the reference commitments. Save the revision, environment, command, fixtures and trace locations. Proceed to [native predictions](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/01_native_rows.md).
