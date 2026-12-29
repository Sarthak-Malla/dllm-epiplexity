# 01 — Problem and current CTCA

[Home](README.md) · [Next: Algorithm](02_algorithm.md)

## 1. Fixed research setup

We restrict the initial investigation to two models: master `m` and auxiliary `a`. The master has vocabulary $V_m$ and the auxiliary has vocabulary $V_a$; these need not be identical.

Both start with $N$ masked generation positions and share $T$ decoding steps. The master owns every commitment and the final output. A fixed schedule commits exactly $K_t$ currently masked master slots at step $t$, with

$$
\sum_{t=1}^{T}K_t=N.
$$

The number of unresolved slots before step $t$ is

$$
n_t=N-\sum_{s=t+1}^{T}K_s.
$$

Under the report's auxiliary-view construction, each unresolved master slot has exactly one corresponding auxiliary mask. Therefore the two views have $n_t$ unresolved masks at the start of each step. Their **total native sequence lengths** need not be the same after commitments, and their native prompt lengths can also differ. Equal decoding budgets do not automatically guarantee equal mask counts if models decode independently; the master-controlled schedule and reconstruction enforce equality here.

## 2. Why equal mask counts are insufficient

Consider an illustrative prompt `I` with three generation masks. The punctuation is omitted from the generation budget in this example.

```text
               slot 1    slot 2     slot 3
Master          " am"    " playing" " outside"
Auxiliary       " am"    " play"    "ing"
```

The master's hypothesis is `I am playing outside`; the auxiliary's is `I am playing`. The word `playing` occupies one master slot and two auxiliary slots. The master's ` outside` has no corresponding text in this auxiliary hypothesis.

| Logical slot | Master | Auxiliary | Linguistic relation |
|---|---|---|---|
| 1 | ` am` | ` am` | Same decoded text |
| 2 | ` playing` | ` play` | Partial word |
| 3 | ` outside` | `ing` | Different text; `ing` belongs to the previous word |

A naive same-index distribution comparison can mistake the suffix `ing` for evidence against ` outside`. The models do not necessarily disagree on `playing`; their tokenizer boundaries differ. Nor should we claim they agree about the complete sentence: the auxiliary hypothesis lacks evidence for `outside` and might genuinely favor a shorter continuation.

The token spellings and example probabilities throughout these notes are synthetic. They have not been verified as the exact native tokenizations of LLaDA or Dream. Leading spaces inside backticks are intentional.

## 3. Three different problems

- **Logical alignment:** identify the auxiliary mask that was created for a given master mask. This is known from reconstruction.
- **Lexical/linguistic alignment:** identify provisional text spans that correspond across the two models, even when they consume different numbers of masks. This is unknown in general.
- **Temporal alignment:** coordinate inference steps and the remaining commitment budget. The master schedule handles this operationally; equal step counts do not imply equal calibration or equal native denoising dynamics.

A fixed correspondence between logical masks is useful for constructing inputs and retrieving logits, but is not a proof of correspondence between the models' hypotheses.

## 4. Current CTCA, as documented in the updated report

Source: *Trajectory-Space Soft Ensembling: Generalized Multi-Model Distribution Fusion for Discrete Diffusion Language Models*, 18 Dec 2026, Appendix S.1, pp. 8–9 (`dLLM__Ensembling-2.pdf`).

### 4.1 Auxiliary reconstruction (S.1.1)

At each step the master retains its native prompt and generation slots. The auxiliary receives its own chat-formatted prompt and a new view of the master's current generation. Contiguous runs of committed master tokens are decoded and retokenized in the auxiliary tokenizer. Each unresolved master slot is represented by exactly one auxiliary mask.

For example, after the master commits ` playing`:

```text
Master:       I [MASK] [ playing]      [MASK]
Auxiliary:    I [MASK] [ play] [ing]   [MASK]
Remaining:      2 masks on both models
```

The auxiliary native sequence expands, but the number of masks remains two. This is reconstruction, not an auxiliary commitment of two independent masks.

### 4.2 Spatial projection (S.1.2)

The report uses master logical intervals $J_j=[j,j+1)$ and maps auxiliary spans $I_i$ onto these coordinates:

$$
\Omega_{ij}=\frac{|I_i\cap J_j|}{|I_i|},\qquad
Q_j(u)=\sum_i \Omega_{ij}P_a^{(i)}(u).
$$

Committed runs have token boundaries derived from decoded prefix lengths. Auxiliary masks inherit their corresponding master unit intervals. Native logit conventions, including Dream's preceding-position logits, are handled before the probability projection.

On unresolved masks, the correspondence induced by reconstruction is one-to-one in logical mask order. It does not discover that two provisional auxiliary predictions jointly describe one master prediction. Unlike the earlier November draft, the updated report specifies logical mask intervals without requiring the unknown physical character length of a masked token.

### 4.3 Vocabulary projection (S.1.3)

The updated report describes three ordered routes for auxiliary token mass:

1. Exact decoded-text single-token match (whitespace preserved; unique mapping where required).
2. Lossless multi-token master decomposition, if enough consecutive master masks are available. Only the first master piece receives the mass; later pieces are scored independently.
3. Sparse relative-anchor embedding fallback for remaining mass.

The resulting transport is slot-dependent. It is normalized after projection:

$$
U_j(v)=\sum_u Q_j(u)T_j(u,v),\qquad
\widehat P_a^{(j)}(v)=\frac{U_j(v)}{\sum_w U_j(w)}.
$$

The master then fuses distributions and commits exactly $K_t$ positions. The updated report addresses the normalization issue of the older draft. The earlier character-span assumption should not be carried over as a criticism of the updated implementation.

## 5. What SA-CTCA is intended to add

| Case (master : auxiliary) | Example | Current explicit support | Proposed support |
|---|---|---|---|
| 1:1 | ` playing` : ` playing` | Exact single-token | Exact span |
| 1:2 | ` playing` : ` play` + `ing` | No explicit cross-row composition | Compose two auxiliary rows |
| 2:1 | ` play` + `ing` : ` playing` | First-piece transport only | Joint evidence across two master rows |
| 2:2 | ` play` + `ing` : ` pla` + `ying` | No explicit multi-span matching | Same generalized span mechanism |
| gap | ` outside` : no span | No explicit hypothesis-level gap | Abstain from auxiliary fusion there |

Exact decoded-text equality is narrower than semantic equivalence. We do not equate ` playing` with ` running`, paraphrases, or merely similar words.

The target is **bidirectional discovery of evidence, but directional fusion**: proposals may originate from either model; all final probabilities and commitments live on the master grid.

## 6. Proposed invariants

- Exactly one forward pass per model per step in the approximate variant.
- Exactly $K_t$ legal master positions committed per step; only the master mutates state.
- No change to prompt formatting, native logits indexing, mask IDs, temperatures or schedule unless independently studied.
- Candidate spans contain consecutive unresolved positions and may not cross committed anchors or other restricted boundaries in the first implementation.
- Each selected alignment consumes a master or auxiliary position at most once. Unmatched positions are allowed.
- Every fused row is finite, nonnegative and normalized.

These are design requirements to verify against the actual implementation, not claims about its current source code.
