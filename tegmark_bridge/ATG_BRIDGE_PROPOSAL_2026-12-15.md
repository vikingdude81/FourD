# ATG Bridge — Arithmetic Tensor Geometry × FourD × Ozaki FP64 lane
**STATUS: REVISED after fresh-context cross-model review (2026-12-15, ChatGPT web via BrowserOS neo — full transcript: `reviews/CHATGPT_REVIEW_ATG_BRIDGE_2026-12-15.md`). Verdicts: D12 revise-before-prereg (add Q_placement specificity + mixed-trace/directional-derivative instruments I3′/J_k + D12c isospectral challenge + holdout discipline); P-OZ1 REJECT Feng-arc gate → replace with arithmetic-certificate protocol; D13 demoted to exploratory only (Fermi function ≡ logistic sigmoid — fatal identification confound); gauge framing accept with revised wording (even/odd payoff decomposition, no derivative claim from γ=±0.9). Execution order per review: D12a → D12b → D12c → gauge-decomp → absence-interaction → revised-P-OZ1 → D13. Progress 2026-12-15: D12c **REPRODUCED** (exhaustive K7 search on 3060, exact pair + 176,400 differing-mix pairs — see `reviews/` hub verification notes and `scripts/iso_pairs_k7.json`); D12a **DONE INCONCLUSIVE** (`D12A_RESULTS_2026-12-15.md`: pooled ρ=0.571 but within-E ρ=−0.115; carrier claim downgraded to arm-existence, dosage test deferred to graded D12b). Remaining gates need their own pre-reg (L3) before running.**

Sources on disk (`E:\research\arith-tensor-geometry\`):
- `openai_arithmetic_tensor_geometry_2026-12-11.pdf` — primary (104 pp, unreviewed OpenAI corpus preprint)
- `openai_beal_primes_order_three_2026-12-14.pdf` — jet-trick application
- `arxiv_2612.21913_cost_of_sharing.pdf` — Feng companion (142 pp, third-party, arXiv): tensor "prices," retrieval recoverability bounds
Context survey: arXiv:2610.17090 (flags several dependent OpenAI manuscripts as unverified — treat instruments as candidates, never theorems).

## 0. The one-sentence bridge

ATG's core move — a single frequency window cannot see an object's *second structural layer*; multiplying two order-1 windows into a jet at frequency u recovers value **and** its derivative — is exactly the failure mode our D10c/D11 measurements found independently: **spectral (frequency-window) summaries of the substrate mis-rank task damage, while a paired placement readout sees it.**

Three measured confirmations from our own ledger that spectral distance is blind:
- §5.61 D10c: spectra rank N (0.113–0.414) above E (0.058–0.175) while competency damage ranks opposite (E .116 vs N .709).
- §5.62 D11: T-DEV spec rel-dist .41–.71 with competency intact (.927); T-NO spec .02–.14.
- Third independent confirmation already logged in RESULTS.md.

That makes FourD a rare thing for ATG ideas: a testbed where we already hold ground truth that a frequency read misses and a paired read catches.

## 1. D12 — the jet readout probe (FourD, offline, cheap — run first)

Question: does an ATG-motivated two-layer instrument (spectrum ⊗ placement cross-term) predict carrier damage ordering where pure spectral distance provably mis-ranks?

Apparatus: **archived D10c/D11 artifacts only** (outputs/d10c_carrier.json, d11_turnover.json, WA/WB + frozen learner biases). Zero re-development.

Instrument suite scored against known competency ratios (arms C, S, E, N; T-DEV/T-NO/T-X):
- I1 spectral rel-dist (baseline — known to FAIL ordering)
- I2 placement distance: ‖wdeg(C) − wdeg(X)‖ (per-node weighted-degree profile — D10c's named carrier coordinate)
- I3 jet analogue: paired window product — spectral readout of the *weighted* Laplacian AND of the diagonal degree embedding together (the cross term between "which walk frequencies" and "where weight sits per node"), e.g. tr(L^k · diag(wdeg)) features, k=1..4
- I4 spectrum + I2 naive sum (non-jet control — the multiplication/coupling must be load-bearing, else no jet credit)

Gates (two-sided, pre-reg):
- P1: I2 and/or I3 rank damage order correctly (E worst, S ≈ C best, N between) on ≥4/5 gated pairs.
- P2: I3 strictly beats I4 (cross-term coupling adds predictive power beyond naive concatenation) — else verdict "pairing sufficient, jet not needed."
- P3: I1 confirmed FAILING as expected (sanity replication of D10c mis-rank on the same archives).
Null outcome is a result: if I2 alone suffices, the "second layer" is first-order placement, not a genuine jet structure — scoped, reported.
x99 byte-identical replication per standing rule.

## 2. D13 — absence dosage vs rank-loss statistics (FourD, low prior, second)

Question: the Law's Dosage sub-law (gap-fill w: share .81→.29 monotone, §5.18) — is "how much structure an absence costs" better fit by a Bose-type capacity tail 1/(e^z−1) (unlimited copies) or a Fermi-type 1/(e^z+1) (one copy per slot) computed from damped powers Σ(uA)^i vs exterior powers of the substrate operator?

ATG frame: rank loss across all primes obeys a rotationally invariant momentum law with Bose tail; switching to exterior powers flips statistics. For a fixed substrate, gap-fill w doses the operator; the entity-share curve is our "capacity loss" observable.

Discipline: this is a FIT-OF-STATISTICS probe, not a physics claim. Two-sided gates: neither tail beats a plain logistic/sigmoid baseline → CLOSED, ATG vocabulary adds nothing (likely outcome; heavy-tail trimming + rank statistics per L5 lessons). Only if a tail family wins with state-matched null does it earn a paper sentence.

## 3. Gauge ↔ lift frame (paper-strength only, no experiment)

§5.41–5.42 result: gauge mates (c ~ −c) are indistinguishable under magnitude payoff, separated only when the functional has an orientation-sensitive first-order term (γ clamp). ATG's parallel construction: two lifts (algebraic vs Teichmüller) are equal at layer 1 and differ exactly at the first-order term (÷ξ = ∂t). Structurally: **gauge mates are layer-1-equivalent records; the γ instrument is a payoff-∂t.** Use in §7 related work / §8 discussion as formal vocabulary for "equivalence class defined by the payoff functional" — the derivative of the payoff with respect to orientation is what breaks the class. Phrase as analogy-with-matched-form, never as evidence.

Also §8: "price of information" (companion paper: local linear maps cannot raise a tensor's price; sharing costs) is the natural formal frame for L2 invariant-reporting — reporting an invariant is refusing to pay for resolution the functional cannot distinguish.

## 4. P-OZ1 — Ozaki limb safe-zone vs ATG recoverability bound (lpf/GPU lane)

Our DIY Ozaki lane is digit-sliced recovery: exact C = Σ_{i+j≤b} 2^(−t(i+j)) A_i@B_j on int8 tensor cores, int32 exact accumulate (= arithmetic under wraparound — the companion paper's rounding↔wraparound link verbatim).

Companion paper's retrieval result: when fractional-to-integer bit ratio stays bounded, best relative error → 1 once width exponents ρ+σ<2 (tensor powers extend to ρ²+σ²<4) — **even where every coordinate-rank test passes.** Our `_int_mm` view bug (error 1.4, no shape error) is the folk instance of that theorem.

Probe (WSL ozaki-venv, 5090; N ∈ {1024,2048,4096}):
- sweep (t, b) limb geometry incl. deliberately starved configs (t=4..7, b=2..8) against int64 limb-pair exactness + final rel-err vs fp64 reference
- registered claim to test: measured recovery-break boundary tracks a predicted (t,b,N-range) safe arc; if yes, emulation configs become theory-certified instead of empirical (tuner knob CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT gains a predicted floor)
- gates: P1 predicted-vs-measured boundary agree within 1 limb step; P2 measured failures below the arc all show the "rank tests pass, signal destroyed" signature
- shape rule from skill: only square GEMMs N≥2048 in-scope; interleave A/B repeats (throttle trap).

## 5. Paper edits (PAPER_OBSERVERS_NET.md) — deferred until D12 lands

- §7 related work: add ATG corpus + Feng companion as the formal literature for "information price" and instrument-resolution limits; one sentence connecting to L2.
- §8 discussion: gauge-as-layer-1-equivalence + payoff-derivative frame; the "spectra mis-rank" finding (D10c/D11) re-presented as a measured instance of a general instrument limit — single-window frequency reads cannot see placement structure. This *upgrades* the existing "spectral distance is a poor proxy" rows from descriptive to instantiated-principle IF D12 P1–P2 pass.
- Claims table: D12 row added with verdict + scope (archived artifacts, one task class).

## 6. Order of operations

1. Cross-model review of this proposal (fresh context; ChatGPT lane) — REQUIRED before any probe.
2. P-OZ1 (cheap, isolated, no FourD surface risk) — first execution.
3. D12 pre-reg commit → run → x99 replicate.
4. D13 pre-reg only if D12 lands positive on the jet-vs-naive question.
5. Paper edits after verdicts, per standing "verdicts before prose" rule (v0 header precedent).
