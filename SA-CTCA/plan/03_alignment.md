# 03 · Select a consistent alignment

**Complete** — [Stage 03 evidence](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/03_evidence.md)

**Entry** — Stage 02 grouped edges. **Output** — Ordered matches and explicit gaps for every paired region.

- [x] Implement the [alignment recurrence](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/02_algorithm.md) on one region at a time. Set only the origin to zero. Allow each admissible span pair and the two one-sided gap moves. Save backpointers through the terminal state.
- [x] Compute the best matched-pair confidence per edge as `max exp((log q_m / r + log q_a / s) / 2)`. Reject scores below the threshold. Rank edges by `(r+s)(C* − τ) − η|j−i|` and subtract the specified penalties for gaps. Keep original tuple masses for fusion.
- [x] Compare unrestricted and banded paths. Apply the band to reachable states and candidate starts. If the endpoint is unreachable, return a logged master-only fallback. Recalculate for every changed state.
- [x] Define deterministic ties before running tests. Proposed rule for equal total rewards is to prefer gaps over a zero-benefit match, then use a fixed transition ordering. Record ambiguity. Implement the C2 control using same-start edges sorted by descending reward with deterministic non-overlap checks on both grids.
- [x] Verify global optimality by enumerating legal paths on tiny grids through 4×4. Assert traceback reaches both endpoints, never crosses anchors and consumes each slot once by match or gap. Include the injected 3 versus 2+2 greedy counterexample and a later shifted `today` match.

**Exit · G1** — [D–F](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/09_full_design_test_spec.md) pass, including F02's exact expression and the path `(0,0) → (1,1) → (2,3) → (3,3)`. Send selected edges with all their matched strings to [fusion](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/04_fusion.md).
