# Stage 03 · Alignment evidence

The [aligner](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/alignment.py) turns each Stage 02 edge set into a monotonic path with explicit gaps. It scores each edge using its best shared-text pair and keeps the original edge and tuple log masses for fusion. The result carries the corresponding region and packed row slice.

The dynamic program applies the band to reachable grid states. When no complete path fits, it returns an all-gap path with the diagnostic `band_unreachable`. For equal scores, traceback prefers fewer zero-reward matches, then the first arrival in row-major order. The ambiguity flag reports exact score ties between paths, including paths that differ only by gap ordering. The same-start C2 control uses descending edge reward and disallows overlap on either grid.

## Verification

- The F02 fixture selected `(0,0) → (1,1) → (2,3) → (3,3)` with score 1.577303016752631. Reversing model roles produced `(0,0) → (1,1) → (3,2) → (3,3)` at the same score.
- With injected rewards 3 versus 2+2, dynamic programming selected the two 1:1 edges and the greedy control selected the single 2:2 edge.
- Exhaustive enumeration agreed with the solver on 64 seeded cases with grid dimensions up to 4×4. These checks cover banded and unrestricted paths, exact traceback scores, gaps, alternate optima, and unreachable endpoints.
- A discovery fixture aligned a later shifted ` today` and verified that new region boundaries and native probabilities yield a fresh path.
- The [focused alignment tests](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_alignment.py) passed 13/13. The combined suite passed 151/151, and [all four frozen replays](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_evidence.md) matched exactly.

Stage 04 can consume `alignment.matches` for each region. Edge positions are region-relative. Gap steps carry no matched tuple evidence.
