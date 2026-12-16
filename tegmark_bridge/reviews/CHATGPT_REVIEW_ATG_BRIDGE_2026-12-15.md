# ChatGPT external review — ATG bridge proposal (D12 / D13 / P-OZ1 / gauge)

Date: 2026-12-15 (PT). Lane: ChatGPT web (Dot acct) via BrowserOS neo, fresh context.
Chat: https://chatgpt.com/c/6b2219c9-ce38-83e8-b192-0e0d4ab91bee ("Review FourD Proposal", model shown "6.3 Astra Extra High", worked 6m42s).
Transcription note: verbatim prose; web-math rendering linearized into ASCII formulas. ChatGPT also produced two artifacts in its workspace (`FourD-external-review.md`, `d12_exact_controls.py`) — not yet mirrored here; the exact 7-vertex graph pair is **pending reproduction** (hub random search, first pass, did not locate it).

Reviewer ground rules honored: fresh context, full program context + full proposal text supplied; external sources flagged as unreviewed AI corpus + arXiv companion.

## Verdict table (as given)

| Proposal | Verdict | Principal concern |
|---|---|---|
| D12 placement | Revise | Retrospective selection and distribution confounding |
| D12 jet | Proceed after revision | Incremental information and correspondence |
| D13 | Exploratory only | Statistical families overlap |
| P-OZ1 | Reject proposed theoretical gate | Incompatible mathematical objects |
| Gauge framing | Accept with revision | Equivalence and derivative definitions |

Overall: **CHANGES REQUESTED before preregistration.** "D12 contains a worthwhile mathematical hypothesis... P-OZ1 has a fundamental theorem-transfer problem. D13 has an identification problem."

## 1. D12 circularity — substantial but recoverable

I2 not formally tautological if competency measured independently, but intervention design + coordinate selection + expected ordering were all outcome-informed; "an instrument that simply identifies which intervention was performed might pass your current P1."

Open distinction the reviewer flags for us: **does the D10c E-arm preserve the multiset of weighted degrees?** If not, E changes both node-strength distribution AND assignment. Three instruments on archived graphs:

- D_labeled = ||d_C − d_X||₂
- D_distribution = ||sort(d_C) − sort(d_X)||₂
- Q_placement = D_labeled² − D_distribution²  (≥0 by rearrangement inequality; "excess correspondence discrepancy")

"Q_placement... directly challenges the specificity of your carrier claim. This is the first experiment I would run."

Holdout revision: D10c = instrument development; freeze all transforms/thresholds; D11 = retrospective cross-intervention transfer only (its headline results already known); hold out entire developmental lineages; keep descendants of a common developed graph together.

Revised gates: R0 reproduce spectral mis-rankings exactly; P1 labeled placement beats sorted-degree + intervention-only baselines on held-out prediction; P2 mixed features added to I4 give meaningful held-out improvement G = MAE(I4) − MAE(I4+I3) with preregistered margin δ (~0.02 competency-ratio units if justified): Established = lower CI bound > +δ; Equivalent = CI ⊂ [−δ,+δ]; Harmful = upper bound < −δ; else Inconclusive; P2b improvement survives marginal-feature controls and dies under broken correspondence; P3 test whether alternative eigenvalue-only instruments repair I1.
Kill the 4/5-arms rule: "even five independent fair guesses have an 18.75% probability of achieving at least four successes"; use paired prediction losses + lineage-clustered uncertainty. If only ~7 arm-level means survive, incremental predictive claim stays descriptive.

## 2. Jet analogy — genuine mathematical opportunity (best part of review)

For symmetric weighted Laplacian L = D − W, m_k = tr(L^k D) = Σ_i d_i (L^k)_ii:
- m_1 = Σ d_i²  → k=1 is a degree-moment control
- m_2 = Σ d_i³ + Σ_i d_i Σ_j W_ij²  → k=2 already carries local weight concentration

**Claimed exact counterexample (PENDING reproduction):** two K7 weighted graphs, identical global weight multiset, identical labeled weighted degrees (7,7,7,8,8,8,9), identical per-node incident-weight multisets, identical full Laplacian spectrum (0,7,8,8,10,10,11), yet tr(L³D) = 37,152 vs 37,154 and tr(L⁴D) = 360,486 vs 360,558 (tr(LD), tr(L²D) equal). → I3 has genuine information beyond full spectrum + complete labeled degree vector.

**Permutation control (dual limitation):** permuting two vertices of A with reference labels fixed changes squared placement distance 0→8 while every mixed trace stays identical → I3 blind to pure reassignment vs frozen record identities.

Exact derivative identity: d/ds [tr((L+sH)^(k+1))]^(1/(k+1)) |_{s=0} = tr(L^k H); H=D recovers I3. Better proposal: **H_X = L_X − L_C** (archived intervention = natural perturbation direction), J_k(X) = tr(L_C^k H_X) — first-order spectral-moment sensitivity in the direction of the actual intervention, keeps the reference frame. Preregister as separate candidate beside I3.

**Overreach list:** claiming FourD implements the arithmetic jet construction, detects a p-adic derivative, or establishes a comparable recovery theorem. Reviewer verified OpenAI corpus contains a Bose-measure construction and products of Witt/ordinary jets in separate manuscripts, but **could not locate the precise half-frequency (u/2) construction from the @App0zai thread in the corpus** — the directional-derivative framing stands independently.

## 3. P-OZ1 — REJECT the Feng arc as proposed

Reviewer read Feng §14.1–14.2, Thm 14.3: the target is a 4-index retrieval tensor Y_ijkl = 1[i=k]1[j=l], approximation restricted to two prescribed pairings X_ijkl = Σ_a A_ij^a B_kl^a + Σ_c C_il^c D_jk^c; ρ,σ = growth of the two channel widths vs alphabet size. Theorem = optimal achievable relative error under that restricted representation + modular decoding.

Feng vs Ozaki mapping table: restricted tensor factorization vs digit-sliced matmul; prescribed pairings vs limb antidiagonals; width exponents vs digit width/truncation depth; representational error vs implementation error; tensor flattening ranks vs shape checks; asymptotic threshold vs finite arithmetic boundary. "These quantities currently lack a demonstrated mathematical correspondence."

The `_int_mm` error-1.4 instance: valuable engineering failure case, **no evidence for Feng's bound**. Quantifier error in our P2: Feng gives circumstances where rank tests pass despite failure; does NOT imply every failing config passes every rank test.

Counterexample (exact rational, config t=4,b=1,N=2): cancellation-driven signal loss without overflow; second config returns exactly 2. Reviewer's exact constants depend on their limb/scaling convention — hub re-run with naive convention gave relerr 256 (fail) and 0.5625 (partial) — direction confirmed (catastrophic cancellation at b=1, no overflow), constants pending artifact.

Replace the arc with an **arithmetic certificate**:
1. Overflow-free condition: K·M_A·M_B ≤ 2³¹−1 (K products, zero-init accumulator, limb magnitude bounds).
2. Omitted-product bound: ||E_omit||_F ≤ Σ_{i+j>b} 2^{−t(i+j)} ||A_i||_F ||B_j||_F; add decomposition residual + reconstruction rounding.
3. Gates: zero violations inside certified safe region; exact agreement retained-int-products vs wide-integer oracle; detection of the known wrong layout via independent limb reconstruction; failure accounting separated (overflow / truncation / cancellation / reconstruction).
Outside the certified region: measure empirical failure rates; a conservative bound does not predict universal failure outside. An empirical one-limb contour is legitimate if fitted on disjoint calibration inputs and frozen before evaluation — "calling that contour Feng's recoverability arc would be overreach without an error-preserving reduction."

## 4. D13 — low prior, decisive confound

**The Fermi function IS the logistic sigmoid**: f_F(z) = 1/(e^z+1) with z = α+βw is identical to a decreasing logistic baseline. With arbitrary z-transforms both families reproduce any curve exactly (z_F = log((1−y)/y), z_B = log(1+1/y)). Favorable fit ⇒ descriptive compatibility at most. Second confound: ordinary/symmetric/exterior powers have different generating functions; occupation-like statistic needs operator, spectral domain, normalization, log-derivative specified.

Cheaper sharper alternative — decompose dosage effect into: (i) probability an entity forms, (ii) concentration conditional on forming, (iii) persistence of an established entity. Compare endpoint interpolation vs monotone regression vs logistic with withheld interior dosage levels. Powerful falsifier noted: a substrate-only predictor gives the same prediction for identical substrate operators across engines — foreign-engine nulls already pressure any substrate-only account.

## 5. Archive-only experiments proposed by reviewer

| Exp | Arms | Decisive gate |
|---|---|---|
| D12a placement specificity | C,S,E,N + matched D11 | Q_placement predicts damage beyond sorted-degree change |
| D12b mixed structural info | all eligible D10c/D11 graphs | mixed terms beat marginal degree + local-moment + spectral controls held-out |
| A-scope engine interaction | intact/deleted × FourD, Kuramoto, Vicsek, foreign competitive | direct engine×deletion contrast; foreign effects inside prereg equivalence margins |
| G-projection payoff symmetry | c, −c × magnitude payoff, both chiral orientations, orientation-sensitive payoff | magnitude equivalence, signed chiral separation, independently evaluated inverted-score collapse |
| **D12c spectral-blindness challenge** (emphasized) | I1 vs low-freq eigen distances, heat-trace frozen grid, full sorted spectrum, mixed traces, directional derivatives | search archive for isospectral/near-isospectral pairs WITHOUT consulting outcomes; a certified isospectral pair with materially different competence is a much stronger limitation than I1 mis-rank |

Overreach guard: three I1 failures establish repeated failure of *that instrument*, not impossibility of spectral prediction generally.

## 6. Gauge — revise the language

Reject "record modulo the payoff functional's first-order term." Correct equivalence: c ~_F c′ ⟺ F(c) = F(c′) ∀F ∈ ℱ (ℱ = available instruments + evaluation conditions). Even/odd decomposition: F_even = (F(c)+F(−c))/2, F_odd = (F(c)−F(−c))/2. Magnitude payoff kills orientation by symmetry; odd component permits discrimination but may be cubic-or-higher — γ=±0.9 finite contrast is NOT a derivative without linearity/limiting argument.

Recommended paper wording: "Records related by sign inversion are observationally equivalent under the magnitude-based payoff used in this experiment. The equivalence is broken by an orientation-sensitive instrument. Record distinguishability therefore depends on the specified family of evaluation functionals."

## 7. Reviewer's synthesis

Three information tiers: (1) global structure — eigenvalues; (2) local structural relationships — mixed traces; (3) record-relative placement — correspondence with developed bearer. The K7 example separates (1) from (2); the permutation control separates (3) from (1)+(2). The archived competency experiments can test which distinctions have functional consequences. "That is a substantive research program even if every imported ATG analogy ultimately fails."

Recommended execution order: **D12a → D12b → D12c → gauge decomposition → absence interaction → revised P-OZ1 → D13.**

## Hub verification notes (2026-12-15)
- P-OZ1 counterexample direction reproduced (exact Fraction arithmetic, naive limb convention): catastrophic cancellation at b=1 without overflow, relative error ≥1 class. Constants are convention-dependent; artifact pending.
- **K7 isospectral pair REPRODUCED (upgraded from pending).** Independent exhaustive search on the 3060 box (WSL, 12-core, 8.8 s; `scripts/iso_search_k7.py`, weights {1,2,3}, degree profile (7,7,7,8,8,8,9), exact integer char-poly keys — no floats) found 14,300 degree-valid graphs, 10 spectral keys with ≥2 graphs, and **176,400 non-isomorphic same-spectrum pairs with differing mixed traces** — including the reviewer's exact values: m = (420, 3906, **37152**, **360486**) vs (420, 3906, **37154**, **360558**), identical char-poly, weight multiset (15×1 + 6×2), degrees (9,8,8,8,7,7,7). D12c's premise (spectrum + weight multiset + degrees do not determine tr(L³D)/tr(L⁴D)) is now established on hub-owned computation. Sample pairs archived: `scripts/iso_pairs_k7.json`. Search pitfalls found and fixed en route: degree-sum arithmetic (Σd=54 ⇒ edge-extra sum 6) and K7 base-weight initialization.
