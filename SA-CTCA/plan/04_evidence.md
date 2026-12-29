# Stage 04 · Fusion evidence

[fuse_spans](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/span_fusion.py) consumes the native rows and Stage 03 alignments and returns fused master rows in packed order plus edge diagnostics. The original token probabilities supply matched coverage. For each verified text, the auxiliary mass is divided across its master tokenizations in proportion to their native tuple probabilities. Projected tuple weights sum to one.

C4 uses the nominal auxiliary weight times the smaller matched coverage. Accepted edges have binary confidence one. C1–C3 use the nominal auxiliary weight on accepted edges. The update scales the full master row and scatter-adds projected contributions at the selected IDs. Sparsity is over candidate tuples, and memory scales with packed master rows and selected tuples. Gap rows keep their native values. Duplicate or overlapping alignment entries raise a structural error.

The projection abstains on an edge if any required text group has zero support, a tuple has invalid native support, or the coverage or projection is invalid. It records a reason and zero auxiliary weight in the diagnostics. The implementation also abstains if a positive effective weight falls below the output dtype’s smallest normal value. Log-domain sums still recover the matched mass for diagnostics when it is representable in float64.

## Verification

The [focused suite](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_span_fusion.py) checks the documented 1:2, 2:1, and 2:2 examples, duplicate discoveries, aliases, invalid and tiny probabilities, the fixed-weight control, gap preservation, and batch isolation. It also runs discovery through alignment into fusion on a three-position toy canvas.

The independent reference enumerates both toy Cartesian spaces with float64 products, builds the joint mixture, and sums out the other dimensions. Across 32 seeded examples per dtype, maximum absolute marginal error was 2.22e-16 for float64 and 3.67e-8 for float32, bfloat16, and float16 inputs. The lower-precision cases used exactly normalized binary fractions and accumulated in float32. These are CPU measurements.

Independent marginal argmax can choose a token sequence outside the projected tuple support. The H13–H14 fixture confirms this behavior for Stage 05’s selection policy.

The focused suite passed 25/25 and the combined CPU suite passed 176/176. All four frozen Stage 00 replays matched exactly.
