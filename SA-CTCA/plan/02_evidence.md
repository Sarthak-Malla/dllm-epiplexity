# Stage 02 · Candidate discovery evidence

[Candidate discovery](/home/juan.guevara/naruto/dllm-epiplexity/dllm/pipelines/tse/ctca/candidates.py) consumes Stage 01's native rows and returns one edge set per region. Edge starts are relative to that region. Each edge groups candidates by exact UTF-8 bytes and then by token-ID tuple on each side. The stored score is the sum of native log probabilities. The aligner can use the scores for ranking and the fusion stage can use them for matched coverage.

- Both directions expand the top 32 lexical seeds. Length one retains all seeds. Longer candidates use at most 16 retained partial spans per start and length with the default settings. Canonical counterparts use full-row scoring and start within the configured band. Verified lengths above the span limit are counted separately.
- Whole candidate tuples must round-trip exactly. Known adjacent token IDs at the region boundary supply context, including committed text. When a neighboring position is unresolved, the check uses the standalone decode at that boundary. Decode and encode caches are bounded and scoped to a discovery call and tokenizer instance.
- Candidates discovered through both searches contribute one tuple per side. Multiple token-ID tuples with the same decoded bytes remain available to fusion. The match representation avoids enumerating pairs of aliases.
- The [toy tests](/home/juan.guevara/naruto/dllm-epiplexity/scripts/tests/test_ctca_candidates.py) cover all nine arities through 3:3, exact and shifted starts, context changes, search bounds, repeated text, an all-gap input, deduplication and tiny native probabilities. The exhaustive two-token oracle contains 22 text/start matches and the beam-width-one control retains 9. Position distributions retain their original probability mass.

With the [cached tokenizer revisions](/home/juan.guevara/naruto/dllm-epiplexity/SA-CTCA/plan/00_evidence.md), discovery found the following exact matches using controlled native rows.

| Text | LLaDA IDs | Dream IDs |
|---|---|---|
| ` Müller` | 385, 96249 | 98918 |
| ` naïve` | 105516 | 94880, 586 |
| `한글` | 56086, 55335, 222 | 23573, 83291 |
| ` déjà` | 24830, 73, 15138 | 45839 |

The `한글` fixture exercises a complete byte span whose intermediate pieces need further decoding. The candidate search and alignment stages use CPU fixtures and synthetic probabilities until the sampler is connected in Stage 05.

The CPU suite passed 138/138, including 27 discovery tests. All four Stage 00 frozen replays matched exactly.
