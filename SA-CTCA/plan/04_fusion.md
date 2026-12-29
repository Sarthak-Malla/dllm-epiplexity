# 04 · Fuse evidence and recover master rows

**Complete** — [Stage 04 evidence](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/04_evidence.md)

**Entry** — One selected edge with fixed starts and lengths, plus native rows. **Output** — Fused master distributions in active-row order and per-edge diagnostics.

- [x] Build a float64 CPU reference that enumerates tiny fixed-length tuple spaces. Independently implement the [sparse rule](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/03_probability_fusion.md) under [CTCA](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca). Use stable log sums for tuple products and at least FP32 accumulation. Compare to the reference before optimizing.
- [x] For each matched string, sum each side's unique tuple probabilities once. Compute `Z_m` and `Z_a` over those strings within this edge only. Allocate `Q_a(c)/Z_a` among the master's realizations of c in proportion to `q_m(v)/Q_m(c)`. Check finite denominators and unit projected mass. Record failed support and skip invalid evidence.
- [x] Scatter-add projected tuple weights by master piece and token ID. Give every member row of an accepted C4 edge the same `λ = w_aux × g × min(Z_m, Z_a)`. Use binary g initially. For C1–C3 use the fixed auxiliary weight on valid accepted edges. Unmatched rows have zero auxiliary weight.
- [x] Apply `(1−λ)p_m + λ p̂_a` once per matched row. Reuse [fuse_probabilities](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/fusion.py) with **master** weight `1−λ` where projected rows are materialized, or verify an equivalent sparse update. Keep unmatched slots exactly master-only. An unmatched tuple inside a matched span still receives its scaled master contribution.
- [x] Test alias multiplicity, repeated discovery, permutations, zero coverage, underflow, excluded IDs, weight endpoints, bounds, normalization and sample isolation. Expose the H13–H14 case where the independent marginal maxima form an unsupported joint token tuple.

| Reference | Expected result |
|---|---|
| H01 · 1:2 | λ = 0.45, fused row [0.7175, 0.2050, 0.0775] |
| H02 · 2:1 | λ = 0.49, rows [0.7755, 0.2245] and [0.90, 0.10] |
| H03 · 2:2 | λ = 0.36, matched tuple mass 0.8208 |
| H04 · both pieces change | Each selected piece reaches 0.678 |
| H07 · sparse support | 1% master coverage caps the equal-weight update at 0.005 |

**Exit · G2** — [G–H](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/09_full_design_test_spec.md) pass. Use absolute tolerances 1e-10 for float64 and 1e-6 for FP32 fixtures, document measured mixed-precision tolerance, and verify production avoids dense joint tensors. Continue to [sampler integration](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/05_sampler.md).
