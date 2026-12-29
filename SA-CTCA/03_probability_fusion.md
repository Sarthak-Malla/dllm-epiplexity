# 03 — Probability fusion and commitment

[Home](README.md) · [Previous](02_algorithm.md) · [Next: Examples](04_worked_examples.md)

## 1. What a span score means

The two model forward passes yield native categorical marginals at masked positions. For a selected alignment edge of fixed lengths $(r,s)$, define surrogate joint distributions over token tuples:

$$
q_m(\mathbf v)=\prod_{\ell=0}^{r-1}p_m^{j+\ell}(v_\ell),\qquad
q_a(\mathbf u)=\prod_{\ell=0}^{s-1}p_a^{i+\ell}(u_\ell).
$$

If every native row is normalized, each product defines a normalized distribution over its entire fixed-length Cartesian tuple space. This mathematical property does **not** make it the true joint distribution of the model's future denoising trajectory. It is a factorized approximation, and the tuple space includes combinations that may not form valid text. Candidate filtering should account for this rather than renormalize the native rows prematurely.

Use raw products (or equivalent log scores) for mass calculations. Geometric means are useful for comparing alignment candidates of different lengths, but they are not normalized probability masses and must not be summed as such.

## 2. Define the shared candidate events

For a selected edge, gather the deduplicated exact-text correspondences found by the bounded search. Let $\mathcal V$ and $\mathcal U$ be the distinct master and auxiliary token tuples participating in those correspondences. Let $\mathcal C$ denote their shared decoded strings.

There may be multiple tokenizations for the same text. For a decoded string $c$, write

$$
Q_m(c)=\sum_{\mathbf v\in\mathcal V:d_m(\mathbf v)=c}q_m(\mathbf v),\qquad
Q_a(c)=\sum_{\mathbf u\in\mathcal U:d_a(\mathbf u)=c}q_a(\mathbf u).
$$

Within a fixed-length span at a fixed start, distinct token-ID tuples are mutually exclusive outcomes of the surrogate distribution. Deduplicate by tuple before summing. If the same text was discovered twice, do not duplicate probability mass. Do not sum across different starting positions or lengths in these coverage calculations: those events can overlap.

Define matched coverage:

$$
Z_m=\sum_{c\in\mathcal C}Q_m(c),\qquad
Z_a=\sum_{c\in\mathcal C}Q_a(c).
$$

Under the fixed-length product model and deduplication, $Z_m,Z_a\in[0,1]$. This is coverage of the discovered matched candidate sets, not coverage of all possible valid alignments. In a top-k search, $Z$ may be small even when a high-quality match exists.

## 3. Transfer the auxiliary distribution onto master tuples

We want a normalized sparse auxiliary distribution over the **master's fixed-length tuple space**. For each matched string $c$, allocate its auxiliary mass to its matched master tuple realizations. An explicit proposed allocation is proportional to the master's surrogate scores within that string:

$$
\rho_m(\mathbf v\mid c)=\frac{q_m(\mathbf v)}{Q_m(c)}
\quad \text{if } \mathbf v\in\mathcal V,\ d_m(\mathbf v)=c.
$$

Then

$$
\widehat q_a(\mathbf v)=\frac{Q_a(d_m(\mathbf v))}{Z_a}\rho_m(\mathbf v\mid d_m(\mathbf v))
$$

for matched master tuples, and zero elsewhere. If $Z_a=0$ or any required denominator is invalid, abstain from this edge. For ordinary positive softmax probabilities the denominators for retained candidates are positive, but underflow and explicit exclusions still need checks. Calculate stable log-domain sums.

This choice preserves auxiliary mass without replicating it across different master realizations. A simpler implementation could choose one verified canonical master tuple per decoded string; however, that introduces a canonicalization bias. The proposed proportional allocation is also master-biased and is not the only possible choice.

## 4. Coverage-aware convex fusion (primary proposal)

Use the TSE model weights $w_m,w_a\geq0$, $w_m+w_a=1$. They may be fixed or depend on the timestep, but begin with a fixed equal-weight baseline to isolate alignment effects.

Let $g\in[0,1]$ represent confidence in the selected alignment. For the simplest implementation, use $g=1$ for accepted edges and $g=0$ for rejected edges. More elaborate soft confidence could use alternative-path margins or held-out calibration; it should not be presented as a calibrated probability without evidence.

Set

$$
\lambda=w_a\,g\,\min(Z_m,Z_a).
$$

Then fuse:

$$
q_f(\mathbf v)=(1-\lambda)q_m(\mathbf v)+\lambda\widehat q_a(\mathbf v).
$$

This is a valid normalized distribution over the fixed master tuple space if the inputs are normalized. It preserves a master contribution even for tuples not present in the matched candidate set, except in the extreme case $\lambda=1$. It does not guarantee that every unmatched tuple keeps its original probability: mixing redistributes mass toward matched candidates. A gap between spans is different: an entirely unmatched master position receives no auxiliary update at all.

Coverage weighting limits the inflation caused by conditioning on a tiny candidate subset. It can also suppress valuable auxiliary evidence for a correct candidate that the master assigns low probability. Test this tradeoff rather than assume the formula is optimal. If $Z_m$ or $Z_a$ is zero, use master-only predictions without attempting normalization.

### Optional alternative: preserve unmatched master mass exactly

For an ablation, restrict auxiliary redistribution to the mass the master already gives to matched tuples. Let $\beta=w_a g Z_a$. For matched tuples define

$$
q_f'(\mathbf v)=(1-\beta)q_m(\mathbf v)+\beta Z_m\widehat q_a(\mathbf v),
$$

and for unmatched tuples use $q_f'(\mathbf v)=q_m(\mathbf v)$. This keeps total matched master mass fixed at $Z_m$ and leaves all unmatched master tuple probabilities unchanged. It is more conservative: it cannot boost the matched set's aggregate mass. Do not combine this variant with the primary mixture unintentionally.

## 5. Sparse marginalization back onto the master canvas

The current TSE sampler expects one row per master position, not a distribution over entire spans. For the $\ell$-th position of a matched master span, define the projected auxiliary marginal:

$$
\widehat p_a^{j+\ell}(v)=\sum_{\mathbf v\in\mathcal V:v_\ell=v}\widehat q_a(\mathbf v).
$$

Under the primary mixture, the corresponding fused row is simply

$$
p_f^{j+\ell}(v)=(1-\lambda)p_m^{j+\ell}(v)+\lambda\widehat p_a^{j+\ell}(v).
$$

This follows by marginalizing the factorized master component. It avoids constructing a $|V_m|^r$ tensor. The auxiliary contribution can be assembled by sparse scatter-add from the matched tuple weights. Each row sums to one when the sparse tuple distribution sums to one.

For the optional matched-mass-preserving variant, the marginal is instead

$$
p_f'^{j+\ell}(v)=p_m^{j+\ell}(v)-\beta\sum_{\mathbf v\in\mathcal V:v_\ell=v}q_m(\mathbf v)+\beta Z_m\widehat p_a^{j+\ell}(v).
$$

For unmatched master slots, set $p_f^j=p_m^j$. Selected edges are non-overlapping; therefore no master row is updated by more than one selected edge at the same step. Do not additionally apply the current CTCA first-piece projection to already fused rows.

## 6. Selection-space confidence

The first variant preserves the existing TSE confidence score:

$$
S_j=\max_v p_f^j(v).
$$

Select exactly $K_t$ eligible masked master positions, commit their argmax tokens, and reconstruct the auxiliary view. This isolates the effect of span alignment and fusion from changes to the commitment policy.

### Optional agreement gating

If adding the report's Jensen-Shannon disagreement mechanism, compare the master row with the **aligned** auxiliary row, not the raw same-index auxiliary distribution. With effective weights $1-\lambda,\lambda$:

$$
D_{\rm JS}^{\lambda}=H(p_f)-(1-\lambda)H(p_m)-\lambda H(\widehat p_a).
$$

A possible selection score is

$$
S_j^{\rm agree}=\max_v p_f^j(v)\left(1-\frac{D_{\rm JS}^{\lambda}}{\log 2}\right).
$$

Here entropy uses natural logarithms. For unmatched positions or $\lambda=0$, use the master-only confidence directly. The weighting already reduces JSD at low auxiliary weight; dividing by $\log 2$ is the two-model bound, not a calibration guarantee. The aligned auxiliary row is conditional on discovered matching candidates; low coverage and alignment ambiguity can create misleading disagreement. Report these quantities separately. A span-level JSD on a common matched-string space with a residual `OTHER` bin is another possible diagnostic, not a required initial change.

## 7. Joint span coherence and the commitment budget

Marginalization loses dependence. Independently choosing token argmaxes does not necessarily yield a high-probability joint tuple. For the first implementation this is an accepted limitation because it keeps TSE's existing sampler intact.

A later variant could treat a matched master span as an atomic candidate group. A group of length $r$ costs $r$ master commitments (regardless of its auxiliary length). For candidate groups $B$ with chosen legal token tuples, solve

$$
\max_{\mathcal B}\sum_{B\in\mathcal B}S(B)
\quad\text{such that}\quad\sum_{B\in\mathcal B}|B|=K_t
$$

and require the selected groups to be non-overlapping and eligible in the current block. Include master-only singleton candidates to ensure the exact budget is feasible. A group utility must be comparable across lengths; the score itself is a separate design decision. Never exceed $K_t$ or reserve extra commits beyond the schedule merely to finish a word. This variant changes the sampler and should be studied separately.
