# 02 — SA-CTCA algorithm

[Home](README.md) · [Previous](01_problem_and_current_ctca.md) · [Next: Fusion](03_probability_fusion.md)

## 1. Core idea in plain language

Both models fill in all the blanks in their imagination, without actually committing those answers. We examine a few likely short sequences of tokens from each model and ask whether they spell the same text. We choose a set of matches that respect left-to-right order and do not reuse a slot. Where the match is plausible, we transfer the auxiliary evidence into the master. Where there is no trustworthy match, we leave the master alone. The master then commits its scheduled number of tokens and starts the next step with a freshly rebuilt auxiliary view.

The left-to-right ordering is an **alignment algorithm**, not a change to left-to-right generation. All masked positions can still be evaluated in parallel and the master may commit any legal subset.

## 2. Inputs, outputs and notation

| Symbol | Meaning |
|---|---|
| $x_t^m, x_t^a$ | Current master state and reconstructed auxiliary view |
| $p_m^j(v), p_a^i(u)$ | Native categorical predictions at unresolved master slot $j$ and auxiliary mask $i$ |
| $N,T,K_t$ | Initial mask count, step budget and scheduled commitments |
| $k$ | Number of top single-token seeds per mask |
| $L$ | Maximum tokens per candidate span, independently for either model |
| $B$ | Candidate beam width (per start and length) |
| $W$ | Optional alignment band in logical mask indices |
| $r,s$ | Master and auxiliary span lengths |
| $d_m,d_a$ | Lossless/context-aware decoded-text functions |

Output: a probability row over $V_m$ at each active master slot, plus optional matched-span metadata and alignment diagnostics. These rows are what TSE consumes.

## 3. Per-step procedure

### Step A — Reconstruct and predict (unchanged)

Rebuild $x_t^a$ from committed master runs and the unresolved mask correspondence. Run both models. Convert model logits into the native distributions with their existing conventions and temperature scaling. Keep the full distributions (or full log-probabilities) available for exact token-ID lookups.

Partition unresolved positions into contiguous regions separated by committed text. Use the known correspondence to associate master and auxiliary regions. In the first version, intersect these regions with the active block to avoid committing or constructing spans across ineligible positions. This is conservative and can miss useful cross-block matches. No span may include committed or padding tokens, cross prompt boundaries, or consume an EOS as ordinary text.

Use native mask row indices for probability lookups, and logical positions for alignment. Do not compress away gaps in the real master canvas.

### Step B — Generate short candidate spans in both directions

For a master start $j$ and span length $r$, a candidate is $\mathbf v=(v_0,\dots,v_{r-1})$. For auxiliary start $i$ and length $s$, use $\mathbf u=(u_0,\dots,u_{s-1})$.

A candidate must fit in a legal contiguous unresolved run. Its score comes from the same two forward passes:

$$
q_m(\mathbf v;j)=\prod_{\ell=0}^{r-1}p_m^{j+\ell}(v_\ell),\qquad
q_a(\mathbf u;i)=\prod_{\ell=0}^{s-1}p_a^{i+\ell}(u_\ell).
$$

Compute in log space. The product is a factorized surrogate, not the model's exact joint probability over the text span.

Candidate discovery:

1. Seed with top-$k$ individual predictions at each unresolved position in both models.
2. Decode each seed and try to retokenize the same text in the other tokenizer. Retain only valid decompositions of length at most $L$ that round-trip exactly in the relevant context. Score them at legal candidate start positions using full native rows, even if their pieces fall outside the top-$k$ seeds.
3. In both directions, additionally generate multi-token seeds up to length $L$ using a small beam. This is necessary for many-to-many matches where neither side has the complete string as a single token. Extend via tokenizer-guided retokenization or hash matching of independently generated spans.
4. Deduplicate by model, position, length and token-ID tuple. Do not count a tuple twice because both search directions discovered it.

This can be implemented with candidate dictionaries keyed by decoded bytes, or a tokenizer trie. Start with a bounded beam rather than enumerate every Cartesian product of vocabulary items. A canonical re-encoding finds only one segmentation; the beam may discover others, but the search remains incomplete.

### Step C — Validate exact text correspondence

An edge between a master span of length $r$ and an auxiliary span of length $s$ is admissible when

$$
d_m(\mathbf v)=d_a(\mathbf u).
$$

Equality must preserve spaces, punctuation, case and byte identity wherever the tokenizer supports it. The decode operator is conceptual: some tokenizers require surrounding context to decode a fragment faithfully. Verify round-trip behavior with the actual model tokenizers; avoid stripping whitespace, Unicode replacement characters or blindly concatenating independently decoded token strings. If boundary validity cannot be established, reject the match or treat it as a clearly labelled heuristic in a separate experiment.

For a fixed position/length pair $(j,i,r,s)$, gather all discovered exact correspondences into one edge. Keep multiple distinct token-ID realizations when appropriate. Reject empty-string and ordinary-text special-token edges. Termination tokens need an explicitly defined separate policy.

### Step D — Select a consistent spatial alignment

Local span matches can conflict. For example, auxiliary slot 3 may be part of a ` play` + `ing` match and must not simultaneously be reused by an unrelated match at master slot 3.

Use a monotonic dynamic program independently within each paired unresolved region. Let a region contain $n$ master and $h$ auxiliary masks (typically $n=h$ under current reconstruction). Number them locally from zero. Define $D[j,i]$ as the best score after consuming the first $j$ master and $i$ auxiliary slots.

Allowed transitions:

- $(r,s)$: consume an admissible pair of contiguous spans, $1\leq r,s\leq L$.
- $(1,0)$: leave a master slot unmatched.
- $(0,1)$: leave an auxiliary slot unmatched.

A path from $(0,0)$ to $(n,h)$ partitions both regions. It allows different span sizes even though both endpoints have equal mask counts. Gaps balance any temporary positional shift.

#### Proposed edge reward

For an exact pair of candidate tuples, use the length-adjusted ranking score

$$
C(\mathbf v,\mathbf u)=\sqrt{q_m(\mathbf v)^{1/r}q_a(\mathbf u)^{1/s}}.
$$

For the edge, let $C^*_{j,i,r,s}$ be the maximum over its deduplicated matches. An initial heuristic reward is

$$
R(j,i,r,s)=(r+s)(C^*_{j,i,r,s}-\tau)-\eta |j-i|,
$$

where $\tau$ is a match threshold and $\eta\geq0$ is an optional shift penalty. Reject edges with $C^*<\tau$ or no candidates. This reward is only for selecting an alignment; it is not a probability and must not substitute for $q_m$ or $q_a$ in fusion. The span-length multiplier, maximum over candidates, and shift penalty each introduce bias and require ablation.

With gap penalties $\gamma_m,\gamma_a\geq0$:

$$
D[j,i]=\max\begin{cases}
D[j-1,i]-\gamma_m,\\
D[j,i-1]-\gamma_a,\\
\max_{(r,s)\in E(j,i)}\{D[j-r,i-s]+R(j-r,i-s,r,s)\}.
\end{cases}
$$

$E(j,i)$ contains only admissible edges ending at $(j,i)$; exclude out-of-bounds moves. Initialize $D[0,0]=0$, other states to negative infinity before processing. Store backpointers. For the initial experiment, zero gap penalties and a positive match threshold allow easy abstention. A narrow band $|j-i|\leq W$ can be used to limit search; if it prevents a legal path, fall back to an unrestricted gap path or the master-only result. Make tie-breaking deterministic.

Example path for ` am` / ` playing` / ` outside` versus ` am` / ` play` / `ing`:

```text
(0,0) --(1,1)--> (1,1) --(1,2)--> (2,3) --(1,0)--> (3,3)
        " am"              " playing"             master gap
```

After traceback, every selected master/auxiliary slot is used at most once in the selected edge list. This prevents reuse *within a step*, not across different timesteps, and does not make the underlying model predictions independent.

A hard best path is a working approximation. A later research variant could sum over plausible paths using forward-backward inference; that requires a more carefully defined path potential and is outside the initial implementation.

### Step E — Fuse matched span evidence

For each selected match edge, construct a sparse auxiliary distribution on the fixed-length master token tuple space, estimate matched probability coverage, and mix with the master's factorized span distribution. See [03_probability_fusion.md](03_probability_fusion.md) for the exact proposed construction and duplicate handling.

Return the fused master marginals for each member slot of the matched span. Unmatched positions use their original master probability rows in the primary variant.

### Step F — Commit and repeat (unchanged initially)

Use the existing TSE confidence score and top-$K_t$ commitment procedure on the fused master rows. Commit exactly $K_t$ legal master tokens, reconstruct the auxiliary view at the next step, and recompute the candidate spans and alignment from scratch. Do not reserve or permanently consume auxiliary slots on the basis of hypothetical matches.

A two-auxiliary-token match to one master token consumes only **one master commitment** if selected. After that commitment, the new auxiliary representation may contain two native committed pieces, while its remaining mask count decreases by one, not two.

## 4. Is it exhaustive?

It supports every finite local alignment arity $(r,s)$ within the configured limit, plus gaps, including one-to-one, one-to-many, many-to-one and many-to-many. Both proposal directions are considered. It is **not** an exhaustive search over vocabulary sequences, tokenizations, alignments of arbitrary length or meanings. It may miss matches due to top-$k$ pruning, finite beams, canonical tokenization, span limits, the positional band or committed anchors.

Without a span bound, beam bound or other search restriction, the candidate count would grow exponentially in span length. The objective is useful inference-time evidence, not complete enumeration.
