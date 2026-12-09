# Broken symmetry as a hostability condition for boundary-negotiation dynamics
### Tegmark bridge — full experiment record (S2, T1, T2), 2026-11-19

Status: working paper record for the `tegmark_bridge/` lane of the FourD program.
All numbers below are reproduced by the scripts in this directory; raw JSON in
`outputs/`. Figure: `outputs/t12_phase_maps.png`.

---

## 1. Framing

Tegmark's Mathematical Universe Hypothesis (arXiv:0704.0646): every
(mathematically consistent, restricted-to-decidable) structure physically
exists; observers are "self-aware substructures" (SAS) within some of them.
The standing objections our lane attacks: the measure problem (how are
structures weighted — Schmidhuber quant-ph/0011122 says by description length;
Müller 2412.02826 by algorithmic probability over observer-moments) and
unfalsifiability (Natal 2411.12562).

Our claim, now backed by three experiments: **structure existence-qua-hospitable
is a computable, falsifiable property.** A dynamical signature we call the
*boundary-negotiation signal* (agent collectives forming persistent basin
boundaries: transition events at which the population's basin assignment flips,
with post-transition preference-attachment clarity significantly above a
label-shuffled null — the canonical FourD readout `boundary_metrics`) is
**annihilated by exact central symmetry** and lives only in a window of broken
symmetry.

Literature file: `lit/REPORT.md` (parent-audited 2026-11-19; 11 indexed papers,
8 PDFs, 9 full-text extracts).

## 2. Protocol (identical across S2/T1/T2)

- Engine: FourD `UniversalEngine` (repo root `universality_test.py`), N=128
  agents on S³ manifold, steps=1000, gradual fatigue. The engine's "topology"
  enters only through the **preference substrate** P: a set of unit direction
  vectors (subsystems). Baseline FourD substrate: cyclic-8 simplex.
- Substrate substitutions are exact vertex sets of polytopes (unit
  circumradius) built in `vfd_bridge/graphs.py`, plus controls.
- Readout: `boundary_metrics(eng, n_shuffles=50)` →
  `null_z` (z-score of post-transition clarity vs shuffled null),
  `cohens_d`, `edge_clarity_r`, `transition_rate` (TR).
- Seeds: 3 per variant (torch+numpy), GPU (`cuda:0`, verified in output JSON).

## 3. S2 — the founding result (vfd_bridge, 2026-11-19 earlier today)

Substrates: full 24-cell (24 vertices), full 600-cell (120 vertices), count-
matched random sets, `antipodal12` (12 random dirs + their exact negations),
and `poly600_s8` (8-vertex subsample).

- Full polytopes: signal dead (null_z +0.2/−0.2, d≈0).
- Random 24/120: alive (z≈+16). → not subsystem count.
- **antipodal12: dead (z=+0.4).** → the mechanism is central symmetry
  (P = −P ⇒ exact pairwise force cancellation), not H4-specific structure.
- poly600_s8: alive (z≈+15).

## 4. T1 — hostability dial (`t1_sas_census.py`)

Random subsample of k of the 120 600-cell vertices, k = 4…120, 3 seeds.
The natural order parameter is the **antipodal-closure fraction** of the
subsample (fraction of rows whose exact negation is also present): it grows
monotonically with k and hits 1.0 only at k=120.

| k | antipodal_frac | null_z |
|---|---|---|
| 8–100 | 0.17–0.83 | +7.5 … +44.8 (alive; k=6 marginal, one seed negative) |
| 110 | 0.92 | +2.9 (dying) |
| 118 | 0.98 | +0.2 |
| 120 | 1.00 | +0.1 (dead) |

The collapse tracks antipodal closure, not size: healthy at 0.83, dying at
0.92–0.98, dead at 1.00.

**RETRACTION (self-audit same day):** T1 and S2 also reported a
"seed-sensitivity/history-bearing" criterion C2 (TR std across seeds > 0.01).
**C2 is confounded and withdrawn:** the subsample/random substrate was
re-drawn per seed, so TR variance across "seeds" measured *structure*
variance, not dynamical history-sensitivity. T2 (fixed structure per variant)
shows TR_std ≈ 0.001–0.002 for *every* structure, alive or dead — TR at this
scale is not a history measure. The null_z evidence above is unaffected (each
z is measured on a fixed structure). Any history claim must come from a proper
T3 design (fixed substrate, varied agent initializations; agreement statistics
of basin *identity*, not event rates).

## 5. T2 — mechanism pinning (`t2_mechanism.py`)

### Exp A — ε-restore on the dead 600-cell

prefs = V + ε·u (u fixed random direction), renormalized. ε=0 is the dead
substrate.

| ε | null_z | TR |
|---|---|---|
| 0 | +0.0 | 0.365 |
| 0.003 | −0.0 | 0.406 |
| 0.01 | +0.3 | 0.511 |
| 0.03 | +2.5 | 0.696 |
| **0.1** | **+17.7** | 0.999 |
| 0.3 | −0.0 | 1.000 |
| 1.0 | +0.6 | 1.000 |

Findings: (i) the signal **restores** from exact-cancellation death — the
mechanism is causal, not correlational; (ii) restoring the symmetry-breaking
is *necessary but not sufficient*: tiny ε stays dead (net induced polarity
below the dynamical noise floor), and large ε **boils** the system (TR→1.0:
one basin dominates, every agent pinned, no boundaries left to negotiate).
The bearer regime is a **Goldilocks window of net preference polarity** —
neither cancellation nor saturation. The full 600-cell at ε≈0.1 with z=+17.7
shows a maximal-symmetry structure is fully *recoverable* to hospitality with
a 10% symmetry-breaking field.

### Exp B — family zoo (3-D polytopes in an R⁴ hyperplane + 4-D hypercube)

| structure | antipodal? | null_z |
|---|---|---|
| octahedron | closed | +1.6 |
| cube-8 | closed | +1.3 |
| icosahedron | closed | −0.7 |
| dodecahedron-20 | closed | −1.7 |
| hypercube-16 {±1}⁴ | closed | +0.3 |
| **dodeca20 − 1 vertex** | one orphan antipode | **+36.8** |
| octa − 1 | orphan | +5.4 |
| cube8 − 1, icosa − 1, hypercube − 1 | orphan | +0.2, +0.8, +0.5 |
| tetrahedron | not closed (zero net sum) | +2.8 |

Findings: (i) **every centrally-closed polytope across families is dead** —
cross-dimensional confirmation of S2's antipodal12 pin; (ii) breaking closure
by a *single* orphaned antipode can fully restore the signal (dodeca−1 →
z=+36.8), but only when the orphan opens a *directional gap* against the rest
of the set — cube−1/icosa−1 stay dead (one orphan among few, or near-uniform
coverage → induced polarity/gap geometry below threshold). (iii) tetrahedron:
not centrally symmetric but zero net polarity; marginally dead (z=2.8).
Net polarity alone is not the full order parameter — **gap geometry** (where
the missing directions are relative to present ones) participates.

## 5.5 D1/D1b — mechanism autopsy (`d1_autopsy.py`, `d1b_fatigue.py`)

Why are centrally-closed substrates dead? Three measurements, one
confirmed mechanism, one killed hypothesis.

**(a) Attention deadlock (confirmed — the general mechanism).** After 1000
steps, accumulated per-subsystem fatigue: 600-cell and antipodal12 =
**exactly 0.00** (all agents, all subsystems); alive substrates (600cell_s8,
cyclic8) = up to 2.97. Reading the update rule:
`F += rate·a + 0.03·excess(a) − recovery·(1−a)`, so F stays pinned at 0
while attention `a_j` never crosses a concentration threshold
(≈ recovery/(rate+recovery)). In an antipodally closed set with affine
influence (0.5+0.3 cos), every attractor pull has a matched repeller of
equal magnitude, so expected attention is exactly uniform — **no subsystem
can win attention long enough to accumulate fatigue**. Fatigue is the fuel
of commitment rotation; without it, agents relax toward fixed axes and
transitions become pure noise crossings: TR seed-locked at 0.365,
post-transition clarity at chance (z≈0). Dead does not mean motionless —
it means unfueled.

**(b) Zero-force certificate (confirmed — sharper for true designs).** The
second-moment matrix M2 = Σ p pᵀ is isotropic **exactly** for the 24-cell
(dev2 = 0.0) and 600-cell (dev2 = 3×10⁻¹⁸): both are exact spherical
2-designs. Under uniform attention (from (a)), the net tangential preference
force is (M2u − u(uᵀM2u))/n, which **vanishes identically for every agent
configuration** when M2 ∝ I. So the full 24-/600-cell substrates are
provably force-free, not just empirically quiet. antipodal12 has dev2 =
0.46 (anisotropic) yet still dies → deadlock (a) is the general mechanism;
the zero-force theorem is the special knife-edge case. (dev4 values in
`d1_autopsy.json` carry Monte-Carlo error from the rotation-average
estimator and are indicative only — do not cite.)

**(c) Mirror-bounce hypothesis (KILLED).** Pre-registered expectation: dead
systems' transitions are basin↔antipodal-basin bounces. Measured bounce
fraction on s3: 0.000–0.003 everywhere, alive and dead. Withdrawn. (Odd
side-observation: on flat4 dodeca-family bounce ≈ 0.67 with z=+21 —
transitions there ARE mostly mirror-pair crossings yet the system is alive;
flagged for T4, not explained.)

**(d) Cross-engine map (flat4 vs s3, same substrates).** 600-cell dead in
BOTH engines (z +0.9 / +0.2) — engine-robust, as the theorems predict.
dodeca20: dead on s3 (z −1.6) but ALIVE on flat4 (+21.2) → that death is
engine/embedding-conditioned, not structural. dodeca20−1: alive in both
(+39.5 / +23.4) — the single-gap restoration is the most robust positive
result in the program.



## 6. Consolidated findings (what we now assert)

- **F1 (robust, cross-family):** exact central symmetry of the preference
  substrate annihilates the boundary-negotiation signal. Sufficient condition
  for death; verified on 600-cell, 24-cell, random antipodal pairs, octa,
  cube, icosa, dodeca, hypercube.
- **F2 (robust):** death is reversible and causal — symmetry-breaking field
  restores; the alive region is a window of net polarity (Goldilocks between
  cancellation and single-basin saturation), with the dead symmetric state a
  knife-edge at one end.
- **F3 (new, one-instance):** single-vertex gap opening (dodeca−1) suffices
  for full restoration in dense direction sets; whether it fires depends on
  gap geometry, not count.
- **F4 (mechanism, confirmed):** attention deadlock — antipodally closed
  substrates hold attention exactly uniform, so fatigue (commitment fuel)
  accumulates at exactly zero; without fatigue there is no commitment
  rotation, only noise crossings. Dead = unfueled, not motionless.
- **F5 (certificate):** 24-cell and 600-cell are exact spherical 2-designs
  (M2 isotropic to machine precision) ⇒ provably vanishing tangential
  preference force under uniform attention. Computable death certificate for
  any candidate structure: check central symmetry, then M2 isotropy.
- **F6 (engine map):** 600-cell death is engine-robust (s3 + flat4);
  dodeca20 death is engine-conditioned (alive on flat4); single-gap
  restoration (dodeca−1) is robust in both. Order-parameter status differs
  per structure — the certificate (F5) is the part that transfers.
- **R1 (withdrawn):** the S2/T1 "seed-deafness = no history" criterion C2 —
  confounded by per-seed structure re-draw; see §4.
- **R2 (withdrawn):** mirror-bounce hypothesis for dead-system transitions —
  measured bounce fraction ≈ 0 on s3 for all structures; see §5.5(c).

## 6.5 Provability ladder (what is claimable at each grade)

**Theorem grade (clean math, third-party checkable):**
- T-A: 24-cell/600-cell are exact spherical 2-designs; M2 = (n/4)I
  (verified to 3×10⁻¹⁸). Under uniform attention the net tangential
  preference force is identically zero for every configuration.
- T-B: in an antipodally closed substrate with affine influence
  0.5+0.3(u·p), the attention-weight multiset pairs exactly
  (w, mirrored), bounding attainable single-subsystem concentration by a
  factor ~4× the uniform share; with recovery-biased fatigue this pins
  F ≡ 0 whenever 4/n_sub·Z < threshold — observed exactly.
- Corollary (death certificate): any structure that is (i) centrally closed
  and (ii) n_sub above the concentration bound is force-free and
  fatigue-dead for this engine family. Computable on any candidate set in
  O(n·d²).

**Empirical grade (reproducible at fixed seeds, commands in §9):**
- T1 collapse dial, T2 restore window, family zoo, D1 autopsy tables.

**Prediction grade (falsifiable by outsiders):**
- Any attention+fatigue collective with symmetric substrate pairing should
  show the fatigue deadlock; the T4 phase boundary should show a boiling
  edge at TR→1; LPF-style market substrates (non-antipodal by inspection)
  should pass the certificate.

**NOT claimable yet:** history-bearing status (R1 pending T3), universality
beyond two manifold engines, anything market-empirical until the
certificate is actually run on LPF substrates (T6).

## 7. What this does to the Tegmark program

Tegmark: all structures exist, weight unknown (measure problem). Our result
carves the ensemble: **inhospitable ⊃ centrally-symmetric loci**, and this is
checkable by direct computation on any candidate structure — Natal's
unfalsifiability objection loses force against *this* part of MUH. It also
discriminates between measure proposals: uniform weighting is wrong (there are
provably dead structures); description-length (Schmidhuber) and
algorithmic-probability (Müller) measures don't currently know about the
symmetry axis at all. "Hospitable iff broken symmetry (with gap geometry)" is
a candidate **support condition** any measure must respect. Dual endpoint from
the VFD lane (vfd_bridge S1): designed-null structure lives AT maximal
symmetry; bearer/boundary structure lives at BROKEN symmetry — two ends of the
Scaling Law of Symmetry, now both measured.

## 8. Next experiments (queued, in order)

- **T3 — proper history test:** fixed substrate, vary only agent init/seeds;
  measure agreement of basin *identity* across runs (mutual information,
  path-space overlap of transition sequences). This is where history-bearing
  state is actually tested; the null is T2's finding that event *rates* are
  seed-deaf everywhere.
- **T4 — polarity–gap phase diagram:** interpolate continuously between
  cancellation (antipodal pairs) and saturation (all-aligned) along two axes
  (net polarity, isotropy/gap structure); locate the alive region boundary;
  expect a first-order-like edge at boiling (TR→1) and a soft edge at
  cancellation.
- **T5 — measure probe:** description-length (LZ on quantized vertex sets) vs
  hostability across a structure zoo — direct empirical comparison of our
  support condition against Schmidhuber-style measures.
- **T6 — bearer readout upgrade:** if T3 shows basin-identity persistence on
  windowed substrates, port the same test to the market-graph lane (LPF basin
  structure is empirically non-antipodal — candidate hospitable structure).

## 9. Reproduction

```
cd FourD
.venv/Scripts/python.exe vfd_bridge/verify_vfd_spectrum.py     # VFD table check
.venv/Scripts/python.exe vfd_bridge/s2_substrate_control.py    # S2
.venv/Scripts/python.exe tegmark_bridge/t1_sas_census.py       # T1 (see R1 caveat)
.venv/Scripts/python.exe tegmark_bridge/t2_mechanism.py        # T2
.venv/Scripts/python.exe tegmark_bridge/d1_autopsy.py          # D1 (isotropy + forensics)
.venv/Scripts/python.exe tegmark_bridge/d1b_fatigue.py         # D1b (fatigue deadlock)
```

## 10. Limitations

- One engine family; 'substrate' = preference geometry, not Laplacian-coupled
  node dynamics (that variant remains open and is the honest upgrade path
  toward VFD-style physics claims).
- 3 seeds per variant; boundary_metrics null uses label shuffling (50).
- Polytope vertices enter the engine as directions only — edge structure of
  the polytopes is unused here (S1 covers the edge/spectral side).
- Gap-geometry dependence (F3) is single-instance (dodeca); T4 must map it.
- C1 threshold (z>3) is conventional, not derived.

## 5.6 T6 — certificate on real market structure (LPF bridge, first shot)

Substrate: 504 daily log-return direction vectors, R^4 basket
(SPY/SMH/IWM/MU), local parquet cache, engine s3/N=128/1000 steps, 3 seeds.

Certificates (structure only):
- market_full: antiFrac=0.133, dev2=0.695, top-PC conc=0.652
- market_60: antiFrac=0.033 — passes the closure certificate easily
- market_60_closed (P+-P control): antiFrac=1.0

Engine states (state = HOSTS if z>3 and tr<0.9; BOILS if tr>=0.9):
- market_60:         z=+109.1 ±154, tr=1.000 -> BOILS (basin jitter)
- market_60_closed:  z=-0.9  ±0.5,  tr=0.351 -> DEAD  (closure kills market data too — certificate causal)
- market_resid_60 (SPY-beta stripped): z=+2.5, tr=1.000 -> BOILS
- market_white_60 (M2^-1/2 whitened):  z=-0.3, tr=1.000 -> BOILS
- protos_k8/16/24 (k-means regime prototypes): z=+2.3/-3.5/-12.1, tr 0.38-0.54 -> DEAD/negative
- random_60_ctrl:    z=+6.0 ±1.0, tr=0.749 -> HOSTS

Reading: (1) the certificate is **causal on empirical data** — antipodally
closing the exact same market sample flips it from active to dead.
(2) But raw market direction sets fail hostability for a *different*
reason than polytopes: cone concentration (conc~0.65) => near-degenerate
macro-sim distances => basin identity jitters every step (tr=1.0), and
whitening/residualizing/prototyping did not restore Goldilocks dynamics.
T6 v1 verdict: **null for the naive bridge**; closure is necessary, not
sufficient. Geometry that survives so far is well-spread open sets
(cyclic8, random, dodeca-1). Next T6b candidate: GEX/strike-day
option-landscape substrates (atlas_index) instead of return directions —
those are LPF's actual preference geometry.

## 5.7 N7 — cyclic orbits vs the certificate (Karkada et al. bridge)

Prompt: X-thread on arXiv:2602.15029 (Karkada/Korchinski/Nava/Wyart/Bahri):
translation symmetry in language co-occurrence statistics provably forces
Fourier geometry (month circles, rippled timelines, lat/long maps) even in
word2vec. Same representation-theory family as VFD/S1 (eigenmodes of a
symmetry-commuting operator) but constructive sign: symmetry of data
statistics *builds* geometry in learned representations.

Probe (outputs/ngon_certificate.json): regular Z_n orbits as FourD
preference substrates, n = 7,8,11,12,13,24 x jitter {0, .1, .25},
3 seeds x 1000 steps:
- NO cyclic orbit hosts (no z>3 anywhere).
- coplanar n-gons (jit=0): dead or anti (rank-2 degeneracy axis).
- full-rank jittered: still dead; n>=12 flips strongly ANTI (z to -14):
  post-transition clarity *below* chance.

Conclusion: the order parameter is not parity/antipodal closure alone but
**uniform closed coverage**: every direction answered at equal distance
(local force balance). Antipodal closure is the n=2 special case; the
month circle is the continuous-rotation case. Both cancel the net force;
negotiation needs a *gap*, not an orbit. Beautiful duality with the paper:
symmetry of statistics -> eigenmodes in the representation (gradient flow
seeks the symmetric solution); symmetry of the substrate -> no fuel for
agents (symmetric fixed point is absorbing). Same Schur coin, opposite sign.
Registered 2602.15029 + follow-up 2610.00647 in vfd_bridge/lit (PDFs on disk).

## 5.8 CERT2 — two geometry scalars, one 19-substrate corpus

Pure-geometry predictors vs freshly recomputed engine fate (3 seeds, 1000
steps, s3; outputs/cert2_corpus.json, cert2_scatter.png):

  Brel = ||net tangential force|| / gross force under uniform attention (fuel)
  conc = M2 top-eigenvalue share (cone congestion); drel = dmin/dmed (spacing)

Findings:
- **Brel = 0 exactly on every antipodally-closed or zero-sum-balanced set**
  (600cell, 24cell, dodeca20, anti12, ngon7/12, market60_closed) and 8/9
  of them are DEAD/ANTI. The one escape: **tetra (n=4) HOSTS at Brel=0** —
  with only 4 prefs, attention noise breaks the balance immediately. The
  theorem's force-cancellation kills dynamics only when balance is
  *many-body-pinned* (antipodal pairs / large designs), not when it is a
  fragile n=4 zero-sum. Certificate needs the pairing condition too.
- **Jitter axis is real and opposite**: market60 (conc .65, drel .025) and
  eps600_0.1 boil at tr≈0.95-1.0 — fuel is abundant there (Brel .08-.14);
  they die from basin degeneracy, not force cancellation.
- All HOSTS sit in the middle band: Brel in [.05,.22] with resolution
  intact (dodeca19, sub600_8) or near-random spacing (random60).
- ANTI remains a third, unsolved mode (protos24 z=-12, ngon12j z=-13.5):
  fuel present, resolution present, and transitions still anti-correlate
  with clarity. Open problem for CERT3.

Honest verdict: Brel(=0)+pairing is a proof-grade DEATH certificate;
conc+tr is an empirical BOIL certificate; neither yet a sufficiency
certificate for hosting. Two failure modes, two axes, one scatter.

## 5.9 E1 — entity watch: birth/death of substructures, directly observed

4000-step runs, basin-occupancy time series (outputs/e1_entities.json/png):

- cell600 / dodeca20 (closed): 0 entity births (occupancy never crosses
  20%), leader flips every 1.7 steps, occupancy entropy 2.98-3.02 (~max
  ln 24). Death signature = pure flicker, nothing ever born.
- sub600_8 (host): 8731 births, entity lives mean 2.8 / max 38 steps,
  entropy 1.34 -> a real ecology: entities are born, live, die.
- dodeca19 (strong host): ONE immortal dominant basin (0 leader changes
  in 4000 steps), entropy 0.79. Strong gap -> crystallization into a
  single persistent entity, not an ecology.
- random60 at long horizon: tr=0.98, z=-32.6 -> it boils at 4000 steps
  despite z=+6 at 1000. HORIZON MATTERS: 'HOSTS' labels are
  horizon-conditioned; logged as caveat for all short-run states.

Taxonomy emerges: closed=no births; Goldilocks=entity ecology (finite
lifespans); strong-gap=one immortal entity (order without negotiation).
'dies and resurrects' is now directly observable as occupancy events.

T7 (selection for hostability, evolving substrates) queued in background.

## 5.10 T7 — selection for hostability: what geometry does selection want?

Evolution over preference multisets (pop 12, 16 gens, fitness = engine z
with boil penalty, single fitness seed; closure mutation deliberately
available). Trace: outputs/t7_evolve.json.

- Fitness climbed 23.8 -> 45.5 and plateaued at gen 8.
- **Selection never kept symmetry**: antiFrac transiently 0.118 at gen 2,
  pruned to 0.0 by gen 5. Closure mutations are available and REJECTED.
  CERT2's axis is causally right: hostability-selection avoids closure.
- **Fuel was selected upward**: Brel 0.31 -> 0.40, the highest in any
  known substrate (dodeca19 is 0.052). Points pruned 16 -> 14.
- **Novel motif discovered by selection: duplicated preferences.**
  Final champion (n=14) has one exact duplicate pair (drel=0). Held-out
  validation (3 fresh seeds): z=+56.2 sd 2.2, tr=0.534 -> genuinely
  HOSTS, stronger than dodeca19 at equal horizon. Removing the duplicate:
  z stays +55.1 but tr jumps 0.534 -> 0.840 (boiling edge). The duplicate
  is a *stabilizer*: repeated preference = weighted attractor.
- Consequence: the substrate is a MULTISET, not a set. Hostability
  depends on multiplicities (weights), not just point positions.
  CERT2 scalars should be computed with multiplicity weights.
Caveats: one evolution run, pop 12; fitness single-seed (but champion
validated held-out). Plateau suggests diminishing returns at this budget.

## 5.11 E2 — the immortal entity is a structure property (18/18)

dodeca19, 4000 steps, 12 seeds x N=128 + 3 seeds x N=64 + 3 x N=256:
- Winner basin identical in 18/18 runs: basin 15, mean share 0.807-0.810
  of all agents, entropy 0.75-0.81, tr~0.263, z 45..125 (all HOST-grade).
- Strict 'zero leader changes' 10/18; the other 8 had exactly ONE flip
  (max_life 3999/4000) — a one-step initialization transient. Effective
  permanence: 18/18.
- Seed-deaf AND density-deaf (N 64->256 changes share by <0.005).
- Mechanism mapped: basin 15's center cos=0.978 to preference vertex 2,
  and cos=-0.706 to the DELETED vertex. The gap does not crown its own
  shadow — it kills the ANTIPODAL RIVAL of its neighbor, and that
  neighbor's basin inherits the world. Gap-as-rival-removal -> attractor
  monoculture. (Russell-zone reading: delete a repeller node, the attractor
  facing it takes the flow.)

## 5.12 T6b — market through the multiset door (weighted prototypes + entity watch)

Regime prototypes (kmeans on 504d SPY/SMH/IWM/MU directions) replicated
proportional to cluster occupancy (total n=60), engine s3 N=128 2000
steps x3 seeds. Outputs/t6b_weighted.json.

k    unw z          wtd z        wtd tr  wtd life_mean/max  wtd share
8    +4.7           +23.5        0.44    5.3 / 55           0.52
16   -4.7           -13.0        0.53    2.7 / 21           0.39
24   -20.0          -55.8 (ANTI) 0.29    1667 / 1999        0.79
raw60: z=+122 tr=1.0 (boil) life_mean 1.37, births 5020 = flicker-only

- Weighting CRYSTALLIZES: duplicates anchor a leader (share .14->.52 at
  k8, .58->.79 at k24; k24-wtd leader never dies in 2000 steps).
- But it does not rescue ANTI: k24 deepens (z -20 -> -55.8): the frozen
  leader makes off-leader transitions clarity-LOSING events. Crystallized
  market = immortal entity, anti-negotiation transitions.
- The genuine win: k=8 WTD HOSTS (z=+23.5, tr=0.44, real entity ecology
  mean life 5.3, max 55). Regime GRANULARITY was the hidden dial: coarse
  weighted regimes -> ecology; fine weighted regimes -> monoculture;
  raw daily directions -> flicker. Flicker->ecology->monoculture spans
  the full E1 taxonomy IN MARKET DATA.
- Brel fell under weighting (.06->.03) while z rose: fuel fraction is
  not monotone in hosting; resolution/weights interact. CERT3 note.

## 5.13 B1 — transplant test: the entity lives in the structure (decisive)

dodeca19 immortal entity, structure swapped to 19 random pts at t=1500,
restored at t=2500; B = bearer carried (u_t + fatigue preserved, fatigue
now mislabeling foreign prefs), C = bearer wiped (u_t + fatigue reset).
3 seeds each. Outputs/b1_transplant.json.

- AWAY phase: entity fully lost in BOTH (share15 = 0.000, a new leader
  arises from the random structure). Bearer continuity bought nothing.
- BACK phase: basin 15 re-crowns COMPLETELY in both — share 0.810
  (vs home 0.806-0.808), lead15_frac = 1.000 for the entire post-warmup
  window (<=100 steps to full recrown, zero later flips).
- B and C are numerically identical on every metric: the bearer's
  preserved history (including fatigue misattached to wrong preferences)
  has ZERO measurable effect on entity identity.
- Verdict: entity = fixed point of (structure x engine). The bearer does
  NOT carry entity identity across structure change. The bearer wall's
  slogan tested in the negative direction: change the structure and the
  entity changes, no matter what the bearer retains. History enters
  identity via SEDIMENTED STRUCTURE (T7 weights = crystallized history),
  not via agent state.
- Market reading: regime identity should live in the sedimented landscape
  (weighted attractors / king-node geometry), not in transient participant
  state. Regime survives participant turnover; regime dies when the
  landscape deforms.
- CAVEAT (bug, recorded): the mode-A guard was missing — 'A' rows also
  swapped structure (they duplicate B). True no-swap control is E2
  (18/18 home share 0.807-0.81), which the back-phase matches exactly.
  B-vs-C comparison (the actual dissociation) is unaffected.
- Follow-up candidate: graded transplant — rotate prefs by angle theta,
  plot recrown-time and entity-identity vs structural deformation;
  gives a quantitative identity-survival curve.

## 5.14 B2 — graded transplant: identity radius and translating entities

dodeca19 prefs rigidly rotated by theta in a fixed 2-plane at t=1500
(planes/rotation identical across seeds; basin centers fixed in space).
3 seeds x 8 angles. Outputs/b2_graded.json.

theta  away_share15  away_leader  recrown15
0      0.810         15           immediate (control clean)
15     0.688         15           immediate
30     0.384         15           167-212 steps
45     0.106          8           never
60     0.012          8           never
90     0.000          8           never
135    0.000          6           never
180    0.000          6           never

- Entity RIDES small deformations: leader stays basin 15 through 30 deg,
  share decaying gracefully (0.81 -> 0.69 -> 0.38). IDENTITY RADIUS
  between 30 and 45 degrees; the cliff is sharp.
- Past the cliff the entity does NOT vanish: it is REBORN at a NEW
  location, deterministically (same leader for all seeds at each theta).
- Geometric check: rotating basin 15's center and finding nearest basin
  centers predicts the handoff: 45-60 deg = knife-edge 15-vs-8 contest
  (cos .864/.766 then .767/.756); 90+ deg basin 8 is the translated
  shadow (observed leader 8 at 45-90; at 135-180 observed 6 vs predicted
  8 with 8-vs-6 razor-thin cos .672/.644 — partial match, translation
  confirmed at the contest level, exact bin handoff noisy at far angles).
- Verdict: entity = relational shape of the structure (gap-shadow),
  NOT a place. Rotate the geometry, the entity translates with it.
  Combined with B1: bearer carries nothing; structure carries the
  entity; and the entity survives relocation because it never lived at
  a coordinate — it lived at the gap's shadow.
- Market reading: a shifted/rotated GEX landscape should re-crown the
  regime at the TRANSLATED king position, not the old strike bin.
  Regime identity = relational shape, testable on strike-lattice shifts.

---

## 7. Related work — entity-identity sweep (`lit_entities/`)

Claim-derived arXiv sweep (12 queries, 142 unique indexed, 14 PDFs audited on disk;
full dossier in `lit_entities/REPORT.md`). Verdict: no found paper combines
entity demographics (E1/E2) + executable identity transplant (B1) + measured
identity radius (B2). Two direct confirmations and three usable imports:

- **2407.21086 "Non-Platonic Autopoiesis of a Cellular Automaton Glider in Asymptotic Lenia"** —
  independent community reaches our immanent-forms conclusion by name: a glider survives
  at engine step ∆t=0.2 and dies at 0.17/0.26. Form exists only as hosted dynamics.
- **2402.10236 (Hamon et al.)** defines CA "individuals" as self-constituting structures
  preserving spatiotemporal unity, and shows multi-entity runs preserving individuality —
  a qualitative entity ecology; our E1 demographics are the quantitative version they lack.
- **2512.09352** builds a structural-persistence order parameter Γ with bimodality test and
  "structural zombie" (activity without architecture) ≈ our boiling state. Import: dip test
  on z/tr distributions for phase separation.
- **2506.03233 / 2607.00220 (Ferrario)**: diachronic identity = mutual reachability under
  admissible transformations; our B2 identity radius is the measured instance.
- **1802.01161 (Conitzer)**: "further facts" puzzle — B1 is an executable case where the
  identity further-fact is absent.
- **2005.03742 (Chan)**: Lenia soliton families incl. collision-survival and composite
  "Synorbium" — suggests composite-entity test (multiset union of substrates → fused basin).
- **2511.05207**: heterogeneous preferences → market niche specialization; supports T6b direction.

**Wedge**: quantitative SAS census + identity certificates, between the CA/alife camp
(phenomenology, no identity tests) and the AI-metaphysics camp (criteria, no simulations).

### 5.15 E3 — perturbation agency test: the entity is an attractor, not a crowd

Imported criterion from Hamon et al. 2402.10236: an "individual" is judged by the
robustness of its spatiotemporal unity to perturbation. Target: dodeca19 immortal
entity (basin 15, N=128, 4000 steps, kick at t=1500, seeds 9201-9203).
Recrowned = basin 15 leader for >=100 consecutive steps; recovered = share15 >= 95%
of home share. (`e3_agency.py`, `outputs/e3_agency.json`.)

| condition | min share during kick | recrown (steps after kick) | recover 95% | post mean share |
|---|---|---|---|---|
| control | 0.722 | — | — | 0.810 |
| teleport 25% of members to random S3 | 0.638 | 0 (never lost crown) | 5 | 0.809 |
| teleport 50% | 0.492 | 0 | 5 | 0.809 |
| teleport 100% (whole crowd vanishes) | 0.208 | 0 | 7 | 0.809 |
| wind (crowd displaced 80% toward far basin) | 0.143 | 5 | 8 | 0.810 |
| noise_burst (engine noise x4 for 50 steps) | 0.065 | 49 | 54 | 0.810 |

Findings:
- **No perturbation of member-state can kill the entity.** Teleporting 100% of its
  members to random points did not even dethrone it: the crown never changed hands
  and home occupancy was back in 7 steps. The basin refills from the geometry —
  identity demonstrably does not live in membership (third confirmation after B1's
  bearer null and B2's translated crown).
- **Displacement is transient**: wind drops share to 0.14 but the crowd streams home
  in <10 steps. The entity behaves like a valley: pour the water elsewhere, it flows back.
- **Only engine-level shocks suppress it**, and recovery time tracks the shock
  duration, not any intrinsic healing: recrown at step 49 of a 50-step noise burst —
  the entity re-crowned the moment the environment calmed, not when the "crowd healed."
- Verdict under the agency criterion: **full robustness (self-maintaining), zero
  behavioral agency (no sensing/acting)** — exactly what the (structure x engine)
  ontology predicts. To kill this entity you must change the structure (B2 radius
  cliff) or the engine (noise, step-size a la 2407.21086's glider); attacks on its
  instantiations are self-repairing. The immortal entity is anti-fragile at the
  member level and fragile only at the substrate/engine level.

### 5.16 E3b — lethality ladder: the mortality surface of an immortal entity

Permanently set each stress axis at t=1500; DEATH = basin 15 never recrowns
(100-step sustained lead) in the remaining 2500 steps. (`e3b_lethality.py`,
`outputs/e3b_lethality.json`.)

- **Noise axis (engine chaos):** x1 alive (share 0.810), **x2 alive but diminished**
  (crown never lost, share 0.375), **x4+ dead** (x4 lead15_post 0.655 but no
  sustained recrown; x32 lead 0.019). Critical noise multiplier in (2, 4].
- **Rotation axis (structure):** 30° alive (0.992), **45° dead**. Cliff matches the
  B2 identity radius exactly — E3b independently re-measures it as a death boundary.
- **Steering axis (engine time-rate):** alive at 1.2, 0.35, 0.15, 0.05, 0.0 — no
  lethal value. CAVEAT: steering multiplies forces AND noise together, so it
  rescales time rather than physics; at 0.0 the configuration is frozen (share
  0.999→0.779 = locked state, degenerate stasis-immortality, not life). The entity
  is immune to engine speed; this contrasts with the Lenia glider (2407.21086)
  where dt changes the physics (asymptotic scheme), not just the clock.
- **Combo probes (2D boundary):** (0°, x2) alive; **(30°, x2) DEAD** although each
  factor alone is sublethal (0.44 crown-flicker, no recrown); (30°, x4) dead;
  (15°, x8) dead. **The boundary is a region, not three thresholds:** the identity
  radius shrinks with noise — critical multiplier ~4 at 0° but <2 at 30°.

Metaphysical payload: the entity's mortality is a closed 2-manifold-ish surface in
(structure-deformation x engine-chaos) space, computable by ladder bisection.
Member-state attacks (E3) are off-manifold: they cannot reach it. Death requires
moving the (structure, engine) pair across the surface.
**Amended by B3 (§5.17): the ROTATION axis of this ladder measures address-loss,
not form-death.** In the co-rotating frame the form survives all tested rotations.

### 5.17 B3 — co-rotating-frame transport: specifying what survives across realizations

Suggested by external frontier-model audit (recurrence-vs-continuity framing).
Protocol (`b3_transport.py`, `b3b_addendum.py`; outputs b3_transport.json /
b3b_addendum.json): rotate prefs by θ at t=1500 (B2 mechanism), leave the grid
fixed, record CONTINUOUS agent directions eng.u_t over the away window
[1600,2600), apply the inverse rotation R(−θ) to them, and only then assign
basins (replicated engine rule argmax⟨u,center⟩, rule_match = 1.000 vs engine
history at every snapshot). Compare the transported 24-bin occupancy against
no-rotation controls at the same seed; baseline = pairwise TV across control
seeds (0.0018–0.0023).

θ   raw_leader  transported_leader  transported share15   TV(raw vs ctrl)  TV(transp vs ctrl)
15   15          15                  0.810–0.811           0.184            0.0005–0.0010
30   15          15                  0.809–0.811           0.534–0.539      0.0012–0.0013
45    8          15                  0.809–0.811           0.828–0.833      0.0015–0.0016
60    8          15                  0.809–0.812           0.926–0.927      0.0016–0.0021
90    8          15                  0.809–0.811           0.938–0.939      0.0015–0.0024*
135   6 (B2)     15                  0.809–0.812           —                0.0018–0.0021
180   6 (B2)     15                  0.811                 —                0.0018–0.0023*
(* = one seed marginally at/above baseline max 0.0023; everything else inside the band)

Wrong-transport controls at θ=45 (b3b): wrong-plane R(−θ) → TV 0.95 (leader 2);
wrong-angle R(−θ/3) → TV 0.53; no transport → TV 0.83. The TV collapse is
specific to the correct inverse rotation.

Findings:
- **The form is the whole distribution, not the winner.** In the co-rotating
  frame the FULL 24-bin population distribution matches the unrotated control
  to within run-to-run noise at every θ tested (≤180°), leader back at 15 and
  share restored to home value 0.81.
- **The B2 identity radius (30–45°) is demoted: it is a property of the fixed
  measuring grid, not of the entity.** What E3b logged as rotation-death (45°
  never recrowns basin 15) is address-death: the form slides along its
  rotation orbit and is fully intact; basin 8 is where the grid partially
  sees the translated form. Raw TV grows with θ (0.18→0.94) exactly because
  grid bins are fixed while the form moves.
- **Zero hysteresis:** the transported away-window distribution equals what a
  fresh run on the rotated structure produces — 1500 steps of prior history
  left no sediment detectable in the distribution (fourth bearer-null
  confirmation, now at distribution level, not just winner level).
- Engine equivariance is empirically clean: no hidden symmetry-breaking in
  initializations couples to the rotation.
- **Consequence for the mortality surface:** pure rotation is a symmetry axis
  — it cannot kill the form. The form's real structural death tests need
  NON-rigid deformation: gap-filling (dodeca19→dodeca20 restores exact
  closure = S2-verified true death), vertex displacement, partial-gap
  interpolation — all measured in the co-rotating frame. Noise-axis deaths
  (E3b ×4) remain real (transport = identity there).
- Updated metaphysics: the Platonic form = the O(4)-orbit of the hosted
  distribution; instantiations = grid addresses. "Death is translation"
  (thesis 5) sharpens to "translation is not death": only symmetry-breaking
  deformation or engine-phase change crosses the mortality surface.

### 5.18 B4a — structural deformation ladder (frame = unchanged geometry)
Design per external frontier audit (distinguish deformation-of vs
loss-of-form; add cap-concentration readout). Weight = row norm of the
prefs matrix (engine uses u·prefs directly; attention renormalizes
activities — verified untouched). Frame fixed by the known unchanged
geometry; no alignment fitting. Window [1000,4000), N=128, 3 seeds.
Native dodeca19 baseline: share15 0.810, tr 0.262, cap(60°,c15) 0.856,
cap_peak 1.000, baseline TV band 0.0008–0.0018.
**Gap-fill ladder** (restore deleted vertex 20 with weight w):
- w=0 dead 20th subsystem (presence, no weight): share15 0.810,
  TV 0.0009 vs native 19-substrate → presence/number of subsystems is
  irrelevant; direction+weight is everything.
- w=0.05→0.85: share15 0.798→0.288 monotone; TV_vs_home 0.012→0.52;
  cap_peak 1.0 (≤0.2) → 0.997 (0.5) → 0.812 (0.85); **cos_peak_home = 1.000
  at every w**: peak stays PINNED and weakens ("weakening peak").
- w=1 (= native dodeca20): leader 12, share15 0.053, cap_peak 0.19–0.22,
  cos_peak_home −0.17: diffuse, different mode. Endpoint reproduces the
  S2/E1 closed-substrate death. No splitting (no bimodal cap) anywhere.
**Vertex displacement ladder** (rotate one vertex in the (v,c15) plane):
- NEAR vertex (cos 0.978 to c15): share15 0.82 (5°) → 0.31 (30°, leader→8)
  → 0.048 (45°) → ~0 (≥60°); cap_peak stays 1.000 throughout,
  cos_peak_home 0.996→0.13: a **moving peak** — concentration survives,
  basin 15 is displaced by a different form (basin 8 takes the crown).
- FAR vertex (min cos to c15): share15 0.43 (45°), 0.41 (60°), recovers to
  0.58 (90°); leader stays 15 at every angle. Relation-specificity:
  at 45°, near-vertex displacement nearly kills (0.048) while far-vertex
  displacement merely weakens (0.43) — ~9x asymmetry.
Note: cap_fix column printed pre-fix (×nsnap=3000 factor) in the first run;
shares recovered by /3000; script fixed.
Signatures cleanly separate: weakening-pinned-peak (symmetrization death),
moving-peak-with-intact-concentration (displacement by rival form),
gradual-weaken-partial-recover (peripheral relation). No split outcome found.

### 5.19 B4b — route-dependence at partial gap fill (hysteresis probe)
Same deformed geometry P(w*) at w*∈{0.25,0.5,0.75}, identical engine
settings; condition 1000 steps on native dodeca19 (A), native dodeca20 (B),
or fresh-at-w* (C); hold to 5000; window [2000,5000); per-500-step buckets;
3 seeds.
Result: A, B, C are numerically IDENTICAL per (w*, seed):
TV(A-mean,B-mean) = 0.0000 at all three w*; bucket series coincide from the
FIRST bucket after the switch (e.g. w*=0.5: d20-warmed first bucket share
0.607 vs steady 0.621). **No route dependence anywhere in the partial-gap
regime** — including conditioning from the fully dead dodeca20 phase, from
which the entity crystallizes within the first 500 steps. The awaited
bistable regime (concentrated via d19 route, diffuse via d20 route) does
NOT exist at these settings: the geometry admits exactly one outcome per w*.
Bearer-null now holds for rigid rotation (B3), history-carrying bearer
state (B1), and non-rigid deformation routes with dead-phase conditioning
(B4b). If bearer effects exist in this space they must live below the
occupancy observable (agent trajectories, within-bin structure, recovery
rate) — not in the measurable attractor.

### 5.20 E5 — arithmetic-substrate invariance (fp32 vs fp64 control)

With emulated-fp64 compute now available fleet-wide (cuBLAS Ozaki
lane, 2026-12-01), we tested whether the bearer's arithmetic precision
is observable at all. Same seeds (9201–9203), dodeca19, N=128, 4000
steps, engine tensors cast float32 vs float64:

- Occupancy histograms **bit-identical**: TV(fp32,fp64) = 0.0000 at
  every seed; share₁₅ identical to full float precision; leader basin
  15 both.
- Per-agent basin labels agree **100%** over the whole [1000,4000) window.
- Final-step trajectory separation between the two arithmetics:
  **1.24–1.38 × 10⁻⁴ rad** (~0.007°) — fp32 rounding (~1e-7) neither
  amplifies chaotically nor reaches a basin boundary.
- Reference seed-band TV (9204 vs 9205, fp32): 0.0018 — all observed
  seed-to-seed variability is genuine initial-condition variability,
  not numerical noise.

Interpretation: at these settings the entity regime is
**contraction-dominated, not chaos-dominated**: a 1e-7 perturbation
decays toward the attractor rather than growing. This is the same
attractor stability that let the entity re-crystallize within 500
steps from a dead-phase warm start (B4b) — now measured from the
inside, at the arithmetic level. The form is invariant even to the
floating-point substrate that instantiates it: bearer-null extended
to the hardware arithmetic itself.

Consequence for method: the entity-lane bottleneck is seed count and
run length, never precision — fp64 buys nothing here. Fp64 (Ozaki)
matters for the *observation* side: p=512–4096 delay-embedded market
spectra and the covariance-metric Ricci lane (metric_lane), where the
"measurement space around market data" is computed from large
eigendecompositions and precision there is load-bearing.

### 5.21 E6 — entity watch on the real LPF market space (38 windows)

Successor to T6/T6b. Per weekly rolling window (126d, 2025-11-10 →
2026-11-20, 38 windows, returns to 2026-12-03), embed all live LPF
tickers into the window covariance's top-4 **fp64** eigendirections
(mode space as S^3; sign convention fixed), run the standard FourD
engine (N=128, 1500 steps, 2 seeds) against the fixed 24-cell grid.
Controls: mode-sign randomized geometry (changes inter-ticker angles);
ticker-shuffle (row permutation — trivially identical, the engine sees
the vector multiset, not labels). Observables: share (largest basin),
nchg (leader changes over [500,1500) x 2 seeds), TV-to-uniform.

Findings:

1. **The real market hosted persistent entities.** 9 windows show
nchg = 0 (leader never changes in 2000 steps). Strongest: a **basin-6
dynasty, 2026-08-24 → 2026-10-13**: six consecutive windows, locked
leader, share 0.355–0.366. The mode-sign control destroys it in 5 of
those 6 windows (nchg_rand 1123–1386). The lock is carried by the
actual market geometry, not by tick density or labels. A weaker
basin-10 dynasty holds Mar–Jun 2026 (3 locked windows).

2. **Lock-in is NOT crystallization — the hypothesis FAILED and the
failure is the discovery.** The Nov-2026 lock-in (top512 = 0.436–0.472,
sample max, with the 11-18 cone focusing event) produced the
**lowest shares in the whole series** (0.207–0.252, nchg 1058–399):
extreme single-mode concentration is a boiling, entity-sterile regime.
Entity-ness is non-monotone in concentration: dynasty windows sit at
top512 ≈ 0.36–0.38; share-vs-top512 correlation over the series is
negative (−0.19, control −0.29). This is the **D1 symmetry-death story
reproduced in real market space**: near-rank-1 geometry ≈ closed
polytope ≈ attention deadlock. A market space needs broken symmetry
WITH rivals (dodeca19-like gap structure) to host; perfect lock-in is
death by closure.

3. **Entity scale.** Locked real-market shares (0.36) are far below
the dodeca19 immortal (0.81): the market's mode geometry has never
been that crystalline. Entity-ness peaked ~mid-Sep 2026 and died in
the Oct-22 boiling window (nchg 1406) before the lock-in began.

Limitations (honest ledger): first windows lost to warmup (Oct-2025
divergence not covered); one seed-pair per window (no seed band
computed for series statistics); grid-basin identity ("basin 6") is
fixed-grid address, not form identity (B3 caveat); mode loadings use
raw (non-delay-embedded) p≈64 covariance per window. Next (E6b, pre-
registered): does entity-ness (share/lock state) have FORWARD edge —
does a locked state predict continuation and boiling predict reversion,
scored against the same event-count discipline as the Russell lane.

### 5.22 E6b — pre-registered forward-edge test (first pass, underpowered)

Pre-registered before scoring: states LOCKED (nchg=0) / MIGRATING
(1–500) / BOILING (>500); portfolio = tickers in the engine-leader
basin (static fp64 replica assignment to the 24 macro centers, equal
weight, benchmark SPY); outcome = forward excess at h = 5 and 20
business days; episodes = maximal same-state runs counted ONCE;
permutation test on episode means; control C1 = static largest basin
(engine leader ignored).

Bug found and fixed during run: first pass compounded portfolio
returns ACROSS tickers instead of averaging per-ticker cumrets
(produced 38% "excesses"); results below are post-fix.

Window level (n = 9/11/16): no clean separation (LOCKED h20 −5.4%,
MIGRATING +6.7%, BOILING −0.4% — locked windows overlap within
dynasties, non-independent).
Episode level (n = 4 LOCKED / 5 MIGRATING / 8 BOILING): LOCKED +2.0%,
MIGRATING +7.9%, BOILING −3.8%; LOCKED-vs-BOILING permutation
p = 0.348. Control C1: +1.1% / +1.2% — the engine-leader choice, not
the static dense cluster, carries whatever separation exists.

Verdict: directional (locked modest-positive, boiling negative) but
honest verdict is INCONCLUSIVE at n=4/8 episodes — no edge claim
possible on 13 months. Deep-history rerun in progress: LPF price
cache being backfilled 10 years via yfinance (price_history.py
--backfill), universe fixed to today's 113 names, E6/E6b to be
re-scored over ~5 years / ~150+ episodes before any edge claim.

### 5.23 E6-deep — ten-year entity watch + pre-registered edge verdict (NULL)

returns_deep.csv: 2,512 days (2016-12-06 -> 2026-12-03), 89-113 names
live per date, from the 10y yfinance backfill of the LPF cache.
466 windows (step 5d), same fp64 mode-space machinery, same controls,
inline forward-excess scoring (e6_deep.py).

EXISTENCE CLAIM SURVIVES the decade:
- 29 LOCKED windows (nchg=0 across both seeds) in 10 years, 7 runs of
  >=2 consecutive windows, max run 8 (2021 melt-up era); locked windows
  cluster in quiet/compressed regimes (2021: 8, 2024: 4, 2026: 13).
- Locked windows are geometry-carried as before: e.g. 2021-08 share
  0.398 vs sign-control 0.270; 2026-02 0.337 vs 0.246. Entities recur
  across regimes; they are not a 2026 fluke.

SIGNAL CLAIM DIES at power:
- Episode-level ex20 (pre-registered states): LOCKED -0.74% (n=13),
  MIGRATING -1.26% (n=72), BOILING -0.79% (n=67).
- LOCKED vs BOILING diff +0.05%, permutation p = 0.98 -> dead flat.
- corr(share, ex20) = -0.047.
- Control means: static-basin -0.69%, random-basin +1.09% — leader-
  basin portfolios do NOT beat a randomly chosen basin over 10 years.
- The 13-month directional hint (LOCKED +2.0 / BOILING -3.8) was
  small-sample noise, exactly as the pre-registration anticipated.

Verdict for the record: persistent entities in real market mode-space
are a replicated REGIME-OBSERVABLE (existence, recurrence,
geometry-carried, lock-in != crystallization), but entity state as a
forward-return signal is a hard NULL over 10 years / 152 episodes.
Any future edge claim must come from a different readout (e.g. the
B4 deformation signatures or lead/lag vs VEX walls), pre-registered
anew. This is the discipline working, not failing.

### 5.24 E7 — the 600-cell absence surface (Law of Absence, queue item 1)

Run: `python tegmark_bridge/e7_absence.py` (outputs/e7_absence.json).
Pre-registered before scoring (protocol + verdict criteria + predictions
P1-P4 in the script header). Substrates: vertex deletions from the exact
600-cell set; single (3 victims), clustered k=4/12/24, dispersed
k=4/12/24 (farthest-point sampling), antipodal-pair k=4/12 (closure
preserved by construction). Engine as E1, N=128, 4000 steps, 3 seeds,
500-step transient excluded. Independent observation: a fixed SO(4)-
rotated macro grid measured every step alongside the standard grid;
HOSTS_ENTITY requires persistence on both.
Method note: first launch exposed an unmeasured-pre-window artifact
(zero rows read as a leader run); no verdict was scored before the fix
(both grids measured every step). disp-ladders accidentally ran a second
closure test: farthest-point sampling on a centrally symmetric lattice
picks exact antipodes, so all disp substrates kept closure_frac=1.0.

Results (std-grid / rot-grid; verdict per pre-registered criteria):

| substrate | nv | closure | verdict | leader max_life (std/rot) | share | entropy |
|---|---|---|---|---|---|---|
| full (closed) | 120 | 1.000 | DEAD_FLICKER | 17 / 26 | 0.093 | 3.02 (~ln24) |
| del1_s1 | 119 | 0.992 | INTERMEDIATE | 22 / 3500 | 0.317 | 1.70 |
| del1_s2 | 119 | 0.992 | ECOLOGY | 256 / 3500 | 0.418 | 1.53 |
| del1_s3 | 119 | 0.992 | HOSTS_ENTITY | 3500 / 1276 | 0.768 | 0.66 |
| clus4 | 116 | 0.966 | DEAD_FLICKER | 15 / 3500 | 0.520 | 0.83 |
| disp4/12/24 | 116/108/96 | 1.000 | DEAD_FLICKER | ~17 / ~20 | 0.093 | 3.02 |
| clus12 | 108 | 0.889 | INTERMEDIATE | 197 / 61 | 0.267 | 1.88 |
| clus24 | 96 | 0.750 | INTERMEDIATE | 172 / 54 | 0.215 | 2.07 |
| anti4 | 112 | 1.000 | DEAD_FLICKER | 23 / 19 | 0.093 | 3.02 |
| anti12 | 96 | 1.000 | DEAD_FLICKER | 15 / 21 | 0.094 | 3.01 |

Phase probe: closed cell at N=32 (nchg 2516) and N=512 (nchg 2085) —
death at both agent numbers.

Findings:
1. **P1 confirmed and strengthened**: closed 600-cell dies at every
   engine phase probed (N=32/128/512), on both grids. Primary falsifier
   of the Law of Absence stands: no persistent entity in fully closed
   geometry.
2. **P2 decisive — the sharpest result of the lane**: deleting 24
   vertices in antipodal pairs yields statistics indistinguishable from
   the intact cell (entropy 3.01-3.02, 0 births, mean leader life 1.7).
   MASSIVE absence hosts nothing when closure is preserved. The
   raw-absence-count hypothesis is refuted; the closure law holds.
3. **P3 confirmed**: a SINGLE vertex deletion (victim s3) hosts a
   dodeca19-class immortal: one basin locked 3500/3500 steps, share
   0.768, entropy 0.66, persisting under the independent rotated grid
   (max life 744-1276 across seeds, all >=500). Minimal absence is
   sufficient on the densest regular substrate we have.
4. **P4 failed informatively**: hosting is a victim-geometry lottery,
   not a dosage ramp. Three single deletions, three fates (immortal /
   ecology / flicker); clustered multi-deletions raise share without
   producing dual-grid persistence (clus4: share 0.52 but std-grid max
   life 15). Consistent with the gap-as-rival-removal mechanism: the
   deletion must fall in a basin's shadow to create an attractor; on a
   dense lattice most deletions cancel.
5. Ecology<->immortal axis updated: sub600_8 (112 absences, dense) ->
   ecology; dodeca19 (1 absence, sparse) -> immortal; 600-cell del1_s3
   (1 absence, dense) -> immortal. Substrate density does not decide;
   absence PLACEMENT relative to basin structure does — the placement
   sub-law now has a second-substrate confirmation.
6. The dual-grid criterion earned its keep: del1_s1/s2 look immortal on
   the rotated grid alone and flicker on the standard grid; without the
   independent grid we would have misfiled both.

### 5.25 E8 — symmetry equivalence and observational absence (external audit response)

Run: `python tegmark_bridge/e8_symmetry.py` (outputs/e8_symmetry.json).
Pre-registered before scoring. Trigger: external audit catch that the 600-cell
symmetry group is VERTEX-TRANSITIVE — all single-vertex deletions are the same
intrinsic geometry in different orientations — so E7's "three victims, three
fates" (RESULTS §5.24) had to be observational artifact, finite sampling, or
implementation-level symmetry breaking.

E8a — rotation-invariant order parameters (deliberately grid-free):
mean resultant length M(t) = ||mean_i u_i(t)||, cap fraction within 60 deg of
the instantaneous mean direction, and the cov-spectrum of the agent cloud;
5 seeds per config, 4000 steps, transient excluded.

| config | M (mean, 5 seeds) | cap | cov-spectrum | fixed-grid share (E7 metric) |
|---|---|---|---|---|
| full | 0.083 | 0.25 | [0.30, 0.27, 0.23, 0.20] | 0.093 |
| anti12 | 0.084 | 0.25 | [0.30, 0.26, 0.23, 0.20] | 0.094 |
| del1_s1 | 0.9362 | 1.000 | [0.876, 0.049, 0.040, 0.031] | 0.317 |
| del1_s2 | 0.9363 | 1.000 | [0.883, 0.047, 0.038, 0.031] | 0.418 |
| del1_s3 | 0.9362 | 1.000 | [0.876, 0.049, 0.042, 0.032] | 0.768 |

Between-config differences <= 0.0001, i.e. below the within-config seed band.
Pre-registered verdict: SAME_FATE / ORIENTATION_ARTIFACT for all three.

E8b — twin transport (B3 method, SO(4) rotations fixed before running):
R_ab = H_{da+db} H_{da} maps deleted vertex da -> db. Engine P_s3 run with
initial agents of s1 (resp s2) pre-rotated by R_13 (resp R_23), same seeds.
All 6 twins: fixed-grid leader locked 3500/3500, TV(transported occupancy vs
native s3) = 0.0000 vs seed band 0.0015; EQUIV=True. Noise is drawn in fixed
coordinates (not equivariant), giving 12-16 deg agent-wise drift by t=4000 —
the attractor held through the drift anyway.

E8c — weighted restoration ladder on del1_s3 (B4a semantics: weight = pref
row norm applied AFTER normalization), 3 seeds:

| w | 0.0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| M | 0.936 | 0.920 | 0.887 | 0.790 | 0.084 |
| share | 0.767 | 0.712 | 0.612 | 0.406 | 0.093 |

Monotone collapse; w=1 reproduces the full-cell death state (M 0.084 vs
0.083; share 0.093) on a second, much denser substrate. Dosage clause
generalizes.

Verdicts and retractions:
1. RETRACTED (E7 finding 4/5): the "victim-geometry lottery" and the claim
   that hosting on the 600-cell depends on WHICH vertex is deleted. Under
   grid-free invariants all single-vertex deletions host the SAME tightly
   concentrated form (M 0.936, cap 1.000). The three "fates" were the fixed
   24-basin measuring grid resolving one true cluster at three different
   orientations relative to its wedge boundaries. This is the first
   computational DEMONSTRATION of observational absence (§4 reading 2):
   the form was there all along; the net failed to count it.
2. RETRACTED (E7): "the placement sub-law is confirmed on a second
   substrate" — what E7 measured was grid placement, not substrate
   placement. The dodeca19 near/far displacement placement result (§5.18)
   is a different, relational measurement and stands.
3. CONFIRMED and strengthened: the closure law. full and anti12 are
   identical under grid-FREE invariants (M 0.083 vs 0.084, cov-spectra
   degenerate) — closure death is observer-independent, unlike del1 fates.
   Minimal absence sufficient: del1 hosts — but now for ALL victims, so
   "minimal absence breaks closure and hosts" is the correct general form.
4. E7 errata adopted (audit): §5.24 has 12 substrates x 3 seeds + 2 probes
   = 38 runs, not 14x3; N=32/512 probes vary POPULATION SIZE, not engine
   phase (noise/fatigue/steering sweeps still open); the birth criterion
   does not separate pre-existing leaders from born-during-observation;
   3500-step persistence is finite-horizon, not literal immortality.
5. Method lesson: basin-occupancy statistics are grid-geometry x form, not
   form. Any future entity claim on regular lattices must report at least
   one rotation-invariant order parameter (M, cap, cov-spectrum).

**E8b description correction (external audit 2026-12-05, adopted).** E8b
pre-rotates the *initial conditions* of s1/s2 into the s3 frame and
shows the resulting occupancy matches native s3. That is evidence of
**attractor convergence from transported initial conditions despite
changed starting points and fixed-coordinate noise drift** — not a
direct transport-and-compare of complete continuous trajectories. E8a's
invariants, not E8b, carry the equivalence claim. No re-run required;
the correction bounds the claim, it does not reverse it.

**Noise-floor anchor (external audit, adopted).** For 128 uniformly
random agents on S³ the expected mean resultant length is ≈ 1/√128 =
0.088. The full-cell and anti12 values (0.083, 0.084) sit exactly at
this unorganized-population baseline, while all del1 configs sit at
0.936. The gap between 0.088 and 0.936 is the quantitative difference
between "no directional organization" and "a form" — observer-
independent, no grid, no threshold tuning.

## 5.26 Q7a — invariant re-audit of B4 (2026-12-05)
Scripts: q7a_b4_invariants.py (pre-registered V1-V3). Exact b4 configs rerun
with E8-grade invariants (M = ||mean u||, cap = fraction within 60 deg of mean
direction), seeds 9201-9203, window 1000-4000. Outputs q7a_b4_invariants.json.

Gap-fill ladder (invariant M, mean over seeds): native19 0.9361 → w0.2 0.9243
→ w0.4 0.9046 → w0.6 0.8661 → w0.8 0.7580 → w1.0 0.0836 = dodeca20 exactly
(0.0836), noise floor. V1 PASS: dilution/closure death is INVARIANT.

Displacement (V2 FAIL = only ONE invariant death): every near-displacement
config at 30/60/90 deg moved the fixed-grid leader to basin 8 (share15 0.31 →
0.002 → 0.000) while invariant M stayed 0.935-0.943 with cap 1.000. The B4
"takeover death" was never a loss of form: it is the SAME concentrated form
parked at a different fixed-grid address — a frame effect, exactly the
observational-absence pattern E8 established for the 600-cell. Far-displacement
rows: leader held 15, M 0.943-0.959.

Hysteresis (V3 PASS): dM(from19 - from20) = 0.0000 at w*=0.25/0.5/0.75
(M 0.9202/0.8886/0.7995 both directions; leader 15 both). Route-independence
survives under invariants; warm-start history fully absorbed by the attractor.

Confidence-ladder update: "two distinct structural death mechanisms" DOWNGRADED
— under rotation-invariant measures there is ONE death (concentration loss via
restored closure). The second "mechanism" was the grid watching the form move.

## 5.27 Q8 — engine-phase domain of validity (2026-12-05)
Script q8_engine_phase.py. 45-point grid steering_strength x exploration_noise
x fatigue_rate x {full600, del1_s3} x 2 seeds, 3000 steps. Outputs
q8_engine_phase.json.

L1 PASS: closure death robust — full600 invariant M stays in [0.0655, 0.0856]
(noise floor 0.088) at EVERY engine phase tested. Closure death is not an
engine-phase artifact.
L2 PASS: gap form robust — del1_s3 M stays in [0.7474, 0.9952] at every phase
(worst: steering 1.4 + noise 0.4; still 8.5x the noise floor).
Fatigue rate has EXACTLY zero effect on invariant M within the observation
window at fixed steering/noise (identical values across all three fatigue
settings): fatigue redistributes WHICH basin leads but cannot by itself
destroy or create concentration.

Gain calibration (dodeca19, steering = 0.707g, g in 0.2..3.0): M falls
monotonically 0.989 -> 0.816, never below 0.8. No kill band: body GAIN is
not load-bearing for the structural route (E9 v1 abort, see 5.28).

## 5.28 E9/E9b — adaptive-foreclosure attempts: logged nulls + scoping result (2026-12-05)
Goal (Q6, pre-registered from When_Identity_Is_Load_Bearing s10): build a
FourD cell where the STRUCTURAL route (fixed preferences + geometry) is
foreclosed and only a bearer carrying body-specific history restores the
form, then run self-vs-wrong-bearer transplant.

E9 v1 (body = steering-gain multiplier): calibration scan g in 0.3..3.0,
M 0.82-0.98, no kill band. Cells NOT scored (pre-registered abort). LOGGED NULL.
E9 b (body = exploration-noise multiplier): calibration grid theta in 0.5..4.0
x c in 0.1..2.0. Worst c=1.0 cell: theta=4.0 -> M=0.4636 > 0.30 foreclosure
gate; rescue branch confirmed (theta=4.0, c=0.1 -> M=0.9118). No foreclosable
pair. LOGGED NULL. Cells NOT scored.

SCOPING CONCLUSION (measured, not assumed): across 45 engine phases (5.27),
a 12-point gain scan and a 40-point noise x gain grid, NO scalar body
parameter acting on global engine dynamics can kill a hostable form — the
attractor absorbs every reparametrization (Q8 L2, E9 nulls), and low-gain
bearsers compensate noise loads. Within this engine family the structural
route is body-parameter-independent — a THIRD independent bearer-independence
null alongside B1 (bearer-state transplant) and E5 (arithmetic substrate).
A load-bearing DEVELOPMENTAL identity test therefore cannot use
form-maintenance as the task: it needs a payoff functional on body-specific
states (the Bearer Theory transformer lane's J(B) structure), not on the
invariant concentration that geometry itself guarantees. FourD answers the
structural-identity half decisively; the developmental-identity half
requires a different payoff architecture than any engine knob can foreclose.

## 5.29 Q7b — invariant re-audit of E6: scalar invariants degenerate on sparse drive (2026-12-05)
Script q7b_e6_invariants.py. All 466 E6-deep windows rerun with E8-grade
invariants (M, cap) plus mode-sign control. Series: q7b_e6_invariants_series.csv.

Result: M is FLAT ~0.732 and cap = 1.000 in EVERY window, state, and control:
LOCKED 0.732 / MIGRATING 0.731 / BOILING 0.731; sign-scrambled control
identical to dM = -0.0002 +- 0.0010 (paired corr 0.948). The E8a discriminants
M and cap are DEGENERATE for 4-vector preference drive: any 4 strong vectors
concentrate the swarm into one dominant cluster; M measures that, not WHICH
cones lead or for how long.

Reading: E6 entity evidence (nchg=0 dynasties, share contrast vs sign control)
lives in the TEMPORAL/BASIN-sequence observables, not in spatial-concentration
scalars. The market-entity row of the confidence ladder therefore cannot be
upgraded by E8a-style scalars; the correct frame-free instrument is the
E7-style ROTATED-GRID transport test (does a LOCKED window stay LOCKED when
the measuring cones are rotated by a fixed prespecified 4D rotation?).
Launched as q7c (q7c_market_rotgrid.py).

## 5.30 Q7c — rotated-grid transport audit: market dynasty does NOT survive (2026-12-05)
Script q7c_market_rotgrid.py (pre-registered R1/R2; fixed R0 = seed-77,
0.7 rad plane(0,1) + 1.3 rad plane(2,3) applied to eng.macro_centers;
same windows/prefs/seeds as Q7b). CSV q7c_market_rotgrid.csv.

R1 FAIL: of 29 fixed-grid LOCKED windows, retention nchg_rot=0 = 2/29
(0.069) vs non-LOCKED baseline 13/437 (0.030) — Fisher n.s.
R2 FAIL: sign-scrambled control retention on the same windows 4/29 (0.138),
ABOVE real prefs. corr(share_rot, share_fixed) = 0.330.

Reading: E6's LOCKED dynasties (incl. basin-6 dynasty Aug-24→Oct-13) are
data×grid-orientation interactions, not frame-free entities. This is the
FIFTH observational-absence collapse (B2 leader cliff, E7 three-fates,
B4 takeover, Q7a takeover re-collapse, E6 dynasty). The market lane keeps
only its NEGATIVE results as frame-free: no price signal (E6-deep) and
no invariant concentration advantage over mode-sign controls (Q7b).
The geometry lane (600-cell/dodeca) keeps its POSITIVE results because
those were audited with invariants + rotated grids from E8 onward.
Methodological law for this program, now five times demonstrated:
any claim from one fixed measuring grid is provisional until the grid is
rotated.

## 5.29a AUDIT CORRECTION (external, 2026-12-05): the market sign-control was an isometry
Verified against committed code (window_prefs + rng.choice sign flip):
(i) P is (n_tickers x 4) — one preference vector PER TICKER (~90-113 of
them) in a 4-D embedding. The "4-vector drive" phrasing in 5.29 is WRONG;
4 is the embedding dimension, not the preference count.
(ii) The sign-scramble applies P -> P D with D = diag(+-1): a global
reflection of the embedding space. Measured: PP^T vs (PD)(PD)^T max diff
= 0.0 EXACTLY. The control preserves every pairwise inner product and
angular distance: it is an isometry of the intrinsic geometry, changing
only alignment relative to the FIXED macro-cone grid.
Consequences:
- 5.29's "control indistinguishable in M" is DOWNGRADED from empirical
  finding to expected-by-construction: rotation-invariant measures of
  isometric configurations MUST agree. It is not evidence that M is
  blind to geometry destruction — the control never destroyed geometry.
- E6's original mode-sign control (eigenvector sign flips) is the same
  isometry (same covariance). E6's real-vs-control share contrast
  measured GRID-ALIGNMENT SPECIFICITY only — precisely the quantity
  Q7c then destroyed. One consistent story.
- Q7c is UNAFFECTED (it rotated the grid itself, independent of control
  design). Demotion of market dynasties STANDS.
- A genuine market null must destroy intrinsic structure: e.g., shuffle
  ticker-to-vector assignment across DIFFERENT windows (randomize P rows
  against each other), or use a random-window control. Parked per
  external recommendation; no new market run launched.

## 5.31 Independent engines: Law of Absence does NOT copy into alignment dynamics (2026-12-05)
Script independent_engine_law.py (pre-registered; one noise-scaling bug
caught and fixed, first invalid run logged in git cccd91b). Kuramoto-like
(mean-field) and Vicsek-like (top-8 alignment) engines, N=128 on S3, K scan
{0,0.1,0.5,1.0}, substrates full600 / del1_s3 / nopref, seeds 9201-9203,
identical 24-cone measurement, noise floor 0.088. JSON
outputs/independent_engine_law.json.

VERDICTS: Kuramoto K>=0.1 DELIMITED (nopref self-orders: M=0.936 at K=0.1,
0.998-0.999 at K>=0.5 - coupling itself breaks the symmetry, preference
geometry non-load-bearing). K=0 LAW_NOT_COPIED. Vicsek: LAW_NOT_COPIED at
all K (never self-orders with this noise level; M<=0.167 everywhere).

KEY OBSERVATION: in BOTH engines M(full) = M(del1_s3) identically at every
K (0.072/0.072 at K=0 ... 0.998/0.998 at K=0.5). The gap changes NOTHING in
alignment dynamics. Mechanistic reading: the absence mechanism proven in
E7/E8/Q8 works by RIVAL REMOVAL inside winner-take-all competition
(fatigue/activity dynamics create one dominant basin; the gap removes the
rival that would cancel it). Alignment coupling has no competitive
selection, so a single missing vertex is a small local perturbation, not a
phase change. Basin shares confirm: no closure-vs-absence contrast anywhere.

SCOPE RESULT (not a refutation): the Law of Absence, in its
basin-concentration form, is a property of geometry paired with
COMPETITIVE-SELECTION dynamics, not of geometry paired with arbitrary
dynamics. The measured triple is sharpened: structure x ENGINE-CLASS x
grid - engine class is load-bearing for the law itself.
NEXT (new pre-registration, not goalpost move): a foreign engine with an
independent formulation of competitive selection (replicator/softmax
winner-take-all on S3) is the correct next universality test.

## 5.32 Disclosure: withheld forms identified and NEW interfaces predicted (2026-12-05)
Script disclosure_inverse.py (pre-registered D1-D3). 8-substrate library
(full600, anti12, del1_s1-s4 incl. unseen-form probe del1_s4, dodeca20,
dodeca19); four fixed grids G1-G4 (identity + prespecified rotations);
observations on G1-G3 (seed 9201); G4 withheld; inference by model-based
simulation of every candidate with DIFFERENT seed (9202 -> cross-seed
generalization, not run-matching). JSON outputs/disclosure_inverse.json.

RESULTS (TV = total variation on 24-bin occupancy views):
  D1 IDENTIFICATION: 8/8 exact-label correct (gate 6/8). PASS.
     Margins: del-family 1.3-2.5; dodeca 0.30; closed forms 0.043.
  D2 HELD-OUT PREDICTION: mean TV(pred, true G4) 0.0015-0.017 vs
     library-mean baseline 0.36-0.79 -> 25-500x better (gate 2x). PASS.
  D3 MULTIPLE OBSERVERS: FALSE/8 -> NULL. A single grid view already
     identifies this library perfectly (id1 = id3 for all 8); extra
     observers add nothing when library forms are well-separated.
     Multiple-observer value should only appear for confusable libraries
     (open question; the margin structure above shows why).
del1_s4 probe (form never targeted before): identified as itself and its
withheld G4 view predicted at TV 0.0015 -- the best held-out score in the
set. The inverse problem (E8 forward direction) is solvable in this
regime: interface views carry enough information to reconstruct the
withheld generating form AND extrapolate to a never-observed interface.

READING: the observation lane now has a POSITIVE result to match its five
collapses: not only can grids hide forms (E8/Q7c), grids can DISCLOSE
forms, and form-knowledge transfers across measuring interfaces.
Three-space separation (P, X, G) gains its inverse-direction evidence.

## 5.33 E10 heterogeneous-body foreclosure: partial positive, gate failed, one wiring bug (2026-12-05)
Script e10_body_signs.py (pre-registered). Body s_i = fixed +-1 (half -1)
per-agent drive signs; bearer record c_i; effective drive = c_i*s_i.
CALIB PASS 3/3 seeds: open naive M=0.936 vs repeller naive M=0.029 --
heterogeneous body forecloses the structural route BY CONSTRUCTION.

CELLS (bodies 9401-9403): C5 same-body transplant M = 0.586/0.569/0.571;
C3 adaptive hill-climb M = 0.41/0.38/0.34 (learned accuracy 81/19/80%);
C6 25%-body-shift M = 0.27/0.28/0.16 (record is body-specific: partial
body change destroys much of the recovery). DEV_IDENTITY gate NOT MET
(C5 < 0.7 all bodies).

TWO DIAGNOSED CAUSES:
1. C4 WIRING BUG: passed signs = sp*c_wrong (wrong-body bearer scored
   against ITS OWN training body, effective ~+1 -> artifact M 0.55-0.64).
   Pre-registered intent (docstring) was s*c_wrong. Discriminating C4-vs-C5
   comparison was never actually run. Bug fix, not goalpost move.
2. LEARNING BUDGET: hill-climb probes are unpaired sequential runs; probe
   noise swamps single-flip signal (one flip changes M by ~0.005 vs probe
   noise). Accuracy plateau caps C5 at ~0.58.

HONEST POSITIVE KERNEL: body-specific record restores form 0.03 -> 0.58
where no generic record can; C6 shows the record is body-attached. That is
record SPECIFICITY evidence without yet meeting the incorporation gate.
E10b (pre-registered below in script header): same cells, C4 correctly
wired, paired-probe hill-climb (common random numbers, same policy, less
measurement noise). Verdict stands as PARTIAL pending E10b; original null
preserved.

## 5.34 E10b: record-specificity discrimination CLEAN; gate still fails on learning budget (2026-12-05)
Same pre-registered gates; only the two diagnosed bugs fixed (C4 wiring,
paired probes). Bodies 9401-9403:
  C1 naive foreclosed: 0.030/0.029/0.029
  C2 open control:     0.936 all
  C4 WRONG-body record: 0.029/0.078/0.029  (gate C4<0.35: PASS all)
  C5 SAME-body record:  0.586/0.569/0.586  (gate C5>0.7: FAIL)
  C3 adaptive:          0.408/0.378/0.349  (gate C3>0.7: FAIL)
  C6 25%-body shift:    0.266/0.278/0.179
  learned accuracy:     81%/20%/81%
DEV_IDENTITY: gate NOT MET. But the identity-discrimination core is now
demonstrated: the SAME bearer record gives M~0.58 on the body it was
learned on and M~0.03 (naive level) on a different body -- a 20x
separation by record-body match alone; records are body-attached objects,
not generic strategies (C6 further degrades under 25% body change).
Remaining failure is a LEARNING-BUDGET limit: random single-flip hill-
climb with 120 adaptation events plateaus at 20-81% body accuracy, capping
C5 at ~0.58 (24 mismatched agents drop M 0.94->0.58).
E10c (resource fix only, gates unchanged): ADAPT 50->20 (300 events),
PROBE 100->150. If C3/C5 still <0.7, the honest conclusion is that this
adaptation budget cannot fully learn a heterogeneous body, and the
developmental-identity claim stays at record-specificity strength.

## 5.35 E10c final: DEV_IDENTITY gate narrowly fails (5/6 conditions); adaptation nearly closes; discovery of the consistent-inversion solution (2026-12-05)
Resource budget only (ADAPT 20, PROBE 150); gates identical. Bodies
9401-9403:
  C5 same-body record: 0.832/0.834/0.876  -> gate C5>0.7 PASS 3/3
  C4 wrong-body record: 0.033/0.029/0.078 -> gate C4<0.35 PASS 3/3
  C3 adaptive:          0.644/0.657/0.713 -> gate C3>0.7 FAIL 2/3 (miss by 0.04-0.06)
  C6 25%-body shift:    0.394/0.484/0.438
DEV_IDENTITY (strict AND over bodies x cells): FAILS -- 5 of 6 gate
conditions pass; the only failures are two adaptive-run scores 0.04-0.06
short of threshold. Recorded as NEAR MISS per pre-registration; no further
goalpost adjustment planned or needed.

MECHANISTIC FINDING (from c_learned accuracy vs C5): the hill-climber
converges to a NEARLY-UNIFORM effective sign -- either c ~ s (accuracy
0.945, body 9402) or a CONSISTENT GLOBAL INVERSION c ~ -s (accuracy
0.03-0.06, bodies 9401/9403). Both host a concentrated form because
dodeca19 is (near-)antipodally symmetric: uniform repulsion assembles the
REFLECTED form (M 0.83-0.88). The learner discovers a global gauge
solution, not 64 individual repairs -- cheaper and faster, but it means
the "record" it converges to is only defined up to a global sign.
Developmental-identity status: record-specificity and body-attachment are
DEMONSTRATED (C4 vs C5, 20x, all bodies); self-acquired incorporation is
strongly supported and nearly closes the pre-registered bar. Stopping the
loop here; further iterations would refine margins, not the claim.

## 5.36 AUDIT NOTE (external, ChatGPT review of PROGRAM_STATUS_FULL b71144d, 2026-12-05)
External review verifies E10c means: correct-record 0.847 vs wrong-record
0.047 (18x). Frames E10 as direction-positive evidence for the Bearer
Theory design-law prediction (bearer-specific non-transferability under
foreclosed structural escape + adaptive bearer). Adopted wording:
PARTIALLY CONFIRMED, direction positive (DEV_IDENTITY near-miss caps it).
Review independently highlights the gauge/equivalence-class finding: the
acquired record determines the body only up to global inversion
(c ~ s or c ~ -s both host form on near-antipodally-symmetric substrates).
Identity-carrier = record-modulo-gauge. Decisive follow-up = open
question 3: asymmetric substrate where inversion is not a solution,
forcing per-agent body knowledge. Review text arrived truncated at
section 3; balance of the review pending.

## 5.37 AUDIT ADOPTION (full ChatGPT review of b71144d recovered + Fourier/gauge follow-up, 2026-12-05)
Full review sections 1-7 recovered via share link. Verdict: no claim
overturned; four qualifications ADOPTED:
1. GATE COUNT CORRECTION: strict per-body accounting = 9 checks (3 gates
   x 3 bodies). E10c: C5 3/3 + C4 3/3 + C3 1/3 = 7/9 pass. The "5/6"
   per-cell wording in 5.35 UNDERCOUNTED passes; corrected here. Verdict
   unchanged: near miss (2 failures: C3 on bodies 9401, 9402).
2. C3/C5 CONFOUND: C3 scores the learning trajectory (early low-M window
   drags the mean); C5 scores the frozen end record. Protocol v2 must
   pre-register learning performance and final acquired competence
   separately. NOTE: this partially explains why C3 (0.64-0.71) trails
   C5 (0.83+) -- C5 evaluates exactly the record C3's learner produced.
3. INCORPORATION SCOPE: E10 adaptation uses simulator-assisted
   counterfactual probes, not enacted-only outcomes. Bearer-claim wording
   must say "counterfactual-probe incorporation", not "enacted
   experience".
4. DISCLOSURE SCOPE (strongest correction): the "unseen-form probe"
   del1_s4 WAS in the candidate library; 5.32's achievement is model
   IDENTIFICATION + out-of-INTERFACE prediction, not out-of-library
   discovery. Library stage table adopted: hidden-member ID DEMONSTRATED;
   unseen-interface DEMONSTRATED; multi-observer NOT demonstrated;
   out-of-library reconstruction OPEN; unknown-family inference OPEN.
GAUGE/EQUIVALENCE-CLASS follow-up (review + Fourier-magnitude/phase
analogy): M(-u)=M(u) -- our order parameter is orientation-blind by
construction, hence both c~s and c~-s satisfy the objective. Two concrete
next experiments adopted: (a) E11 asymmetric (chiral) substrate where
inversion is NOT a symmetry solution + direction-sensitive scoring, to
force per-agent body knowledge; (b) hyperspherical-harmonic measurement
on S3 as a richer instrument than 24-cone occupancy or M alone (would
separate concentration, orientation, antipodal symmetry).
Priority for next phase per review: equivalence-class characterization,
independent competitive-engine validation, out-of-library disclosure.

## 5.39 Foreign competitive-selection engines: variants C and D both LAW_NOT_COPIED (scope narrowed)

Two foreign engines with capacity-based rival removal (no FourD dynamics
code), same apparatus/grid/seeds as 5.31, gates identical.

Variant C (capacity-limited softmax WTA attractor; top-q claimants keep
basin, losers displaced to next-best; q in {1.0,0.6,0.35,0.15}):
all LAW_NOT_COPIED. Diagnostic: M(full)=M(del1_s3) IDENTICAL within
noise at every q (0.072/0.072, 0.077/0.078, 0.067/0.067, 0.069/0.068),
and NO macroscopic concentration on either substrate (M at/below noise
floor 0.088). NOPREF gate clean (0.085).

Variant D (density-discounted attraction, cumulative occupancy EMA;
BETA in {2,10,50}): all LAW_NOT_COPIED; M even LOWER (0.013-0.019) —
crowd-discount actively anti-concentrates.

Mechanistic reading: the del1 absence cascade in FourD is NOT captured
by generic competitive selection. A plain nearest-vertex attractor field
scatters agents diffusely (M=0.072 on full600 ≈ FourD's diffuse 0.083)
but the single-vertex deletion never breaks the symmetry in these
engines. What FourD's del1 concentration additionally requires is
unidentified; leading candidate is the per-agent x per-subject fatigue
memory with first-arrival steering (rival removal with HISTORY), not
per-step capacity. The Law's confirmed domain therefore stays NARROWER
than "competitive-selection dynamics": currently only FourD-class
fatigue-steered engines. No third variant chased — two negative variants
with identical gates recorded as scope narrowing, not gate movement.

## 5.40 Out-of-library disclosure: OL1 PASS 4/6 (prediction), OL2 FAIL 0/6 (geometry)

disclosure_outoflibrary.py (targets del2_1, del2_2, del1_s5, rand16,
rand24, dodeca17 -- none in the 8-member library; library = full600,
anti12, del1_s1..s4, dodeca20, dodeca19). Surrogate observer: cone-
mixture forward model, free geometry (19 free unit 4-vectors + per-
vertex amplitudes + concentration), Adam 1200 on KL over views G1-G3,
scored on withheld G4. Baseline: best library member with same fit
(only alpha/kappa free).

OL1 (free reconstruction predicts withheld G4 better than best library
member): PASS 4/6 at the pre-registered 4/6 gate.
  del2_1:  tv 0.021 vs 0.665  (32x better; library totally misled)
  del2_2:  tv 0.428 vs 0.451  (marginal)
  rand16:  tv 0.333 vs 0.520
  rand24:  tv 0.164 vs 0.216
  FAIL del1_s5: 0.412 vs 0.135 -- library del1_s3 near-matches target
  FAIL dodeca17: 0.193 vs 0.103
  Pattern: the two failures are targets NEAR the library (library
  member nearly IS the target); wins are where no library member
  resembles the target. Genuine out-of-library predictive discovery:
  the observer constructs a non-library model that predicts a
  withheld interface better than any library member it was given.

OL2 (reconstructed VERTEX SET close to true target geometry, Chamfer):
FAIL 0/6. Free-geometry reconstructions fit the cone-histogram
distributions (cham_recon 0.51-0.62) without recovering the actual
point set; library baselines score cham ~0.005-0.01 when a library
member nearly equals the target (subset artifact inflates library
side, noted honestly, but recon side is clearly non-identifying).

Interpretation: interface-level disclosure and form-level disclosure
are SEPARATE capacities. A surrogate can beat every library model at
predicting a withheld observation while remaining blind to the true
generating geometry -- latent-mixture freedom buys prediction without
identification. Form-level out-of-library recovery (if pursued) needs
stronger identifiability: more views, structured priors on vertex
sets, or constraints tying recovered atoms to dynamical basins.
Logged as mixed result; OL2 kept as open problem, not chased.

## 5.41 E11 chiral substrate + gamma instrument: record specificity survives, GAUGE SURVIVES (payoff-symmetry finding)

e11_chiral_gauge.py. Chiral 600-cell subset (one vertex from each of 19
antipodal pairs, P disjoint from -P) + direction-sensitive score
gamma = frac(near P) - frac(near -P). Calibration 3/3 clean; naive open
C2 M=0.858 gamma=+1.0 (substrate behaves as designed); naive repeller
C1 foreclosed (0.041-0.044, gamma=0).

Result table (M, gamma): bodies 9401/9402/9403 --
  C3 adaptive:  0.590,-0.69 | 0.603,+0.70 | 0.653,-0.76  (all < 0.7 gate)
  C4 wrong-body record: 0.045 | 0.043 | 0.082  (PASS all; gamma ~ 0)
  C5 same-body record:  0.762,-0.89 | 0.764,+0.89 | 0.802,-0.94 (PASS all)
  C7 final competence == C5 (audit-adopted separation; passes 3/3)
  C8 flipped-record probe: 0.764,+0.89 | 0.762,-0.89 | 0.804,+0.94
  c_learned accuracy vs body: 0.055 | 0.945 | 0.031
DEV_IDENTITY2: NOT MET (C3 3/3 below gate; same recurring adaptive
weakness as E10c: final competence passes, learning trajectory misses).

KEY FINDING: record specificity is clean on the chiral substrate
(C5/C4 ~17x separation), and the gamma instrument works beautifully
(|gamma| ~ 0.9, sign cleanly separating gauge mates) -- BUT the flipped
record hosts EQUALLY WELL (dM < 0.005 on every body). Chirality did NOT
break the gauge. Mechanistic correction to the 5.35/5.37 reading: the
gauge is NOT (only) a substrate-symmetry artifact. M measures agent-cloud
CONCENTRATION and is reflection-invariant for ANY substrate:
M(cloud) = M(-cloud) trivially, because |-mean| = |mean|. The equivalence
class c ~ s / c ~ -s is defined by the PAYOFF FUNCTIONAL, not the
substrate's automorphism group. The Fourier analogy sharpens: M is
magnitude, and no choice of chiral substrate makes a magnitude
orientation-sensitive.

Design implication (E12 candidate, NOT yet run): to force literal body
knowledge, the FITNESS must be orientation-defined (e.g. score =
M * max(gamma, 0), or direct form-atom matching), so the inverted
record is strictly payoff-better. Until then, "identity-carrier =
record-modulo-gauge" is the correct bearer claim, and its scope is
payoff-relative. Third consecutive C3 trajectory miss (0.59-0.71 across
E10c/E11) with 6/6 C7 final-competence passes: credit assignment, not
competence, is the adaptive bottleneck.

## 5.42 E12 orientation-defined fitness: DEV_IDENTITY3 POSITIVE (literal body knowledge)

e12_orientation_fitness.py (pre-registered 8fa6531). Same chiral
substrate as E11; the PAYOFF is changed: fitness = M * max(gamma, 0),
used inside the hillclimber's paired probes. The inverted gauge-mate
(gamma ~ -0.9) is now payoff-ineligible by construction; the hidden
body s still must be inferred from probes only.

Calibration 3/3 clean (open fit=0.858, repeller-naive fit=0.0).
Per body (M, gamma, fit):
  C3 trajectory:  0.443 | 0.423 | 0.357 (fit; reported, does not cap)
  C4 wrong-body:  fit 0.0016 | 0.0 | 0.0017   (gate <0.15 PASS all)
  C5 same-body:   0.805,+0.94,0.754 | 0.764,+0.89,0.681 | 0.764,+0.89,0.681 (PASS)
  C7 competence:  fit 0.754 | 0.681 | 0.681 (PASS all)
  C8 gauge probe: fit 0.0 (gamma flips to -0.94/-0.89, clamped) (PASS all)
  C9 c_learned accuracy vs body s: 0.969 | 0.945 | 0.945 (gate >0.7, 3/3)
DEV_IDENTITY3 POSITIVE: per-body gates 3/3 + literality 3/3.

Contrast with E11 (M-only fitness): identical harness, accuracy was
0.055 | 0.945 | 0.031 (two bodies chose the inverted gauge). Changing
ONLY the payoff functional flipped selection to the literal record on
those bodies while C5/C7 competence levels stayed the same (0.76-0.80).

Interpretation:
1. Literal body knowledge is LEARNABLE when the payoff is
   orientation-sensitive; record-modulo-gauge is confirmed as a
   property of the payoff functional, not a limit of bearer identity.
   The E10/E11 gauge is now fully explained and its escape demonstrated.
2. Bearer design-law correspondence strengthens: what a bearer
   incorporates is selected by what the system's success criterion
   measures. Identity claims must name the payoff.
3. C3 trajectory fitness (0.36-0.44) still lags final competence --
   the recurring credit-assignment weakness persists even on the
   correct solution path; competence, not trajectory, carries these
   verdicts (consistent with 5.41).
Caveats: one engine seed per body (9201/9202/9203) as in E10/E11; the
orientation signal is available to the learner THROUGH fitness (by
design -- body remains hidden); single fitness form tested (max(gamma,0)
clamp); hyperspherical-harmonic variants untested.

## 5.43 Developmental-architecture audit + buried foreclosure null logged (2026-12-05)

Full-repo audit requested by user (plasticity / history-incorporation / spectral
selection / bearer coupling, cross-referenced vs E8-E12): see
`AUDIT_DEVELOPMENTAL_2026-12-05.md`. Headline: two disjoint bearer formalisms
(root enacted b_t loop with competency metrics vs bridge permanent c record)
each lack exactly the other's ingredients; every history channel in the repo
carries an always-on recovery/decay term — no permanentization exists anywhere;
substrate edges/spectra have never coupled dynamically (RESULTS L291 flags the
open upgrade path).

Newly logged prior null: `fourd_foreclosure.py` (Q6 cell: structural route
foreclosed via pref-scale 0.15 + bearer_weight 2.5, identity seeded into b_0
sustained only by the incorporation loop) was already run —
`outputs/foreclosure/result.json`, 6 seeds: div_wrong 0.0036±0.0007 vs falsifier
div_fals 0.0035 — no non-transferability. Mechanistic reading: b_t is 8-dim and
decays (≈25-step horizon); it cannot carry a 128-agent body identity. This null
plus E10c/E12 positives delimit the Q6 cell: foreclosure must be applied at the
c-channel's dimension and permanence, with an enacted growth rule. No new
simulations run in this section.

## 5.44 D0 retrospective re-analysis of the lesion/path-dependence suites (2026-12-05)

Zero-new-simulation re-scoring of `outputs/hysteresis_test/` and
`outputs/criticality_sweep/` with explicit recovery-time accounting, prompted
by the external review triage (AUDIT_DEVELOPMENTAL sec.7).

1. Path dependence reproduced from raw per-seed data (n=30):
   clarity_at_lesion ANOVA F=1795.5 (2,27) — direct 0.2415, ramp_up 0.1089,
   ramp_down 0.2956 — and NEW: d_immediate ANOVA F=1796.1 (2,27)
   (direct -0.0704, ramp_up -0.0230, ramp_down -0.0465). The lesion RESPONSE
   is as path-dependent as the pre-lesion state. Direction: bodies ramped UP
   into fatigue are damaged LEAST by an identical lesion; bodies held flat
   at final fatigue are damaged MOST. Consistent with something built
   during the ramp being lesion-protected, and with floor effects in the
   ramp_down arm; the old scalar clarity metric cannot separate these.
2. Recovery-time accounting (the NaN the review missed): in the permanence
   suite all 10/10 lesion runs "recover", but t_recovery = 2998-3000 for 9/10
   seeds — i.e. exactly at lesion OFFSET. Recovery there is fatigue elasticity
   at lesion end, not spontaneous repair. The criticality sweep at the same
   nominal fr≈0.217 (steps=1800, lesion peak inside the known transition
   band 0.18-0.27) instead reports frac_never_recovered=0.7. The two suites
   disagree because "recovery" was defined against different baselines and
   windows; neither suite logged a bearer-channel or structure instrument.
3. Verdict (reclassification, not refutation): the old lesion/path data
   support (a) strongly path-dependent STATE differentiation and (b) elastic
   transient lesions. They contain NO evidence of constitutive permanent
   developmental change, because no instrument existed that could detect one
   (scalar clarity + no consolidation state logged). All prior "persistent
   deficit" wording is reclassified as fatigue-state carryover.
   Motivating consequence: permanentization threshold + enacted record
   channel are prerequisites — tested next in D1 (pre-registered 8f089f7).

## 5.45 D1 enacted developmental identity (2026-12-05) — POSITIVE

Pre-registered 8f089f7; D1a null + D1b amendment 361937f; run proc_4b4ee423fb04,
outputs/d1_log.txt (D1a) + outputs/d1b_log.txt + outputs/d1_enacted.json (D1b).

Question: can the system SELF-GROW the bearer record from its own activity
history -- proprioception (per-agent antipodal-side read), eligibility trace
(beta=0.9), and a CONSOLIDATION THRESHOLD (Theta=7) -- with no external
learner, no counterfactual probes, no access to hidden body signs s, under
the E12 orientation payoff?

CORRECTION 2026-12-05 (ChatGPT share audit, adopted): the G3/G5/G4 numbers in
the first version of this section (0.839-0.848, gamma 0.97-0.99, churn
33,198 vs 293, G5 0.816-0.835) were transcription errors from pre-run notes;
they do not appear in any D1 output file. The values below are re-stated
from the authoritative outputs/d1_enacted.json == outputs/d1b_log.txt
(byte-consistent with each other). Verdict POSITIVE 3/3 unchanged; all gates
pass by wider margins than originally written.

ENACTED_IDENTITY POSITIVE 3/3 bodies:
- G2 zero-noise: accuracy(c vs s) = 1.000 x3; record-probe fit 0.8579,
  gamma 1.000.
- G1 eps=0.15 perceptual noise: accuracy 1.000 / 0.984 / 1.000; fit 0.8580,
  gamma 1.000.
- G3 frozen self-grown record: same-body (C5) fit 0.8579, gamma +1.0;
  wrong-body (C4) valid fitness M*max(gamma,0) <= 0.0018 (raw M 0.047-0.058,
  gamma ~0); gauge-mirror (C8) M 0.8555 with gamma = -1.0 -> valid fitness
  0.000 exactly. Note: the mirror record retains FULL raw competence; only
  the payoff clamp max(gamma,0) kills it. Specificity/literality claims are
  therefore payoff-relative, as E11 disclosed.
- G5 permanence (record frozen, no adaptation pressure, 2000 steps):
  fit 0.8578, gamma 1.0 -- consolidated change persists in structure.
- G4 ablation (prediction FALSIFIED then re-specified as turnover, disclosed):
  Theta=0 accuracy stayed 1.0 (threshold not needed for accuracy under
  15% noise) but tail-window (last 2000 steps) flip churn: Theta=0 = 190
  flips/body (total 1050-1140) vs Theta=7 = 0 tail flips (total 64).
  The consolidation threshold is load-bearing for PERMANENCE
  (non-reversibility of committed record changes), not for acquisition.
  Without it the record never consolidates -- it tracks.

Mechanism: q_i,t ~ c_i*s_i (own response to own record); the committed-flip
rule makes each wrong-signed slot self-correcting (post-flip reads
anti-oriented again -> flips back), so wrong states cannot persist and
correct states have negative drift under noise (0.85(+1)+0.15(-1)=+0.7).
Commitment irreversibility + noisy self-sensing => body knowledge with
zero privileged access and zero search.

Scope: chiral 600-cell-subset substrate, one payoff form (fit=M*max(gamma,0)),
3 bodies, one seed/body, eps=0.15. Learning time not optimized (convergence
within first ~few hundred steps). D1a (Theta unreachable) logged as parameter
spec bug, not scientific negative.

Meaning: the E10-E12 identity arc's missing weld is closed in this setup --
permanent, body-specific, AND self-grown is jointly realizable. Credit
assignment via proprioceptive eligibility is sufficient here; no credit-
assignment miracle needed. Next: D2 (developing substrate) + D2-T transplant
battery -- does hostability depend on substrate history, and does identity
live in bearer, substrate, or the relationship?

## 5.46 D2 developing substrate + transplant cells (2026-12-05) — substrate-side NEGATIVE, bearer-local identity confirmed

Pre-registered cd82e97; D2a crash (numpy mask into torch index; logged
d2a_crash_log.txt, fix 516098d); full run proc_3c7ba02366ca,
outputs/d2_log.txt + d2_substrate.json. NOTE: an interim report quoted
numbers before the log was read and was retracted in-session; nothing
unverified was ever committed.

Substrate channel developmental (use-drift eta=0.002, consolidation
freeze SIGMA=1500 uses, far-field addition K=16/W=250/cap24) under the
D1 self-grown bearer; histories A (clean) vs B (transient 20%
bearer-lesion window steps 500-1500, later overwritten by D1 rule).

Verified results (3/3 bodies):
- Bearer re-convergence: acc_A = acc_B = 1.000 (D1 rule robust to lesion).
- P1 SUBSTRATE-MEMORY 0/3: final node-set displacement 0.0097-0.0098,
  5x below the 0.05 gate. Histories A/B converge to nearly identical
  substrates.
- P2 3/3 PASS: developed bearer works on FRESH substrate (fit 0.858,
  gamma 1.0) -- body knowledge is substrate-agnostic as pre-registered.
- P3 3/3 PASS: substrate swaps cost ~0.02 fit.
- P4 relationship/pair-specificity 0/3: pre-registered NULL confirmed;
  own-pair and cross-pair spreads both 0.02. No identity term in the
  bearer-substrate RELATIONSHIP in this design.
- T1 fresh bearer on developed substrate: fit 0.0 (naive half/half
  record gives gamma=0; consistent with E12 calibration).

Mechanism: consolidation freeze fired at ~step 220 (128 agents / 19 nodes
~ 6.7 uses/step, SIGMA=1500) -- BEFORE the lesion window (500-1500).
The permanentization threshold acted as a FIREWALL against substrate
individuation: early-committed structure is protected from later
history. And pre-freeze drift is history-nonspecific anyway: both
histories drive the cloud toward the same converged bearer solution
(c=s unique fixed point), so use-driven drift attracts to the same
node positions regardless of path.

Net: in this harness developmental identity is BEARER-LOCAL. The record
channel (D1) carries identity; the substrate channel individuates
nothing. Timing control D2b (SIGMA=inf, plasticity open throughout)
running; if displacement stays <0.05 with open plasticity, substrate
individuation requires history in the BODY/CLOUD, not in the bearer
path alone.

SCOPE QUALIFICATION 2026-12-05 (ChatGPT share audit, verified by code):
D2/D2b call Dev.to_torch(eng) at the TOP of every timestep (line 128),
which executes `eng.fatigue = torch.zeros(...)` (line 107) -- the
engine's per-agent x per-node fatigue history is erased every step.
The D2/D2b substrate therefore developed on a FATIGUE-MEMORYLESS
engine. The null is scoped: node-substrate history injection fails in
the memoryless-engine regime; it has NOT been tested with the engine's
native fatigue memory preserved throughout development. (Cross-link:
D5 §5.49 separately shows fatigue history alone does not copy the Law
into foreign engines -- so neither tested route individuates, but the
combination "fatigue-bearing engine + developing node substrate" is
untested and remains open.)

## 5.47 D4 ordered spectral gating (2026-12-05) — NULL-convergence; gating leaves no substrate fingerprint

Pre-registration: `d4_ordered_gating.py` commit `6281d66` (rewritten onto the
exact D2 SignEngine harness before commit; first draft's wrong-engine imports
caught at compile/smoke). Run `proc_696c78223f6a`, `D4_EXIT 0`; log
`outputs/d4_log.txt`, json `outputs/d4_ordered.json`.

Design: gate = Laplacian low-pass (Lc+I)^-1 on bearer drive via the
nearest-preference graph, recomputed each step. Plastic regime (SIGMA=inf,
never freezes). Arms: none | gates [600,1000)+[2400,3400) | gates
[600,1600)+[3000,3400) — same 1400-step budget, slot sizes swapped in time.
Frozen control (SIGMA=1500) on both order arms.

Results (all 3 bodies 9401-9403, engine seed 9201):
- P1 ORDER-ON-PLASTIC: 0/3. Δfit = 0.0000 and node-set disp = 0.0000 for
  every body; all three plastic arms give identical acc 1.000 / fit 0.819 /
  19 nodes.
- P3 FROZEN CONTROL: 3/3 PASS (Δfit = 0.0000; frozen fit 0.842-0.843).
- Verdict per pre-registration: NULL-convergence.

Stronger than expected: the two ORDER arms are not merely within tolerance —
they are exactly indistinguishable, and additionally identical to the UNGATED
arm (plastic fit 0.819 in all arms). Gate placement within the converged
phase leaves zero detectable trace on the final substrate. Mechanism is the
same attractor convergence as D2: bearer endpoint (c*signs fixed point)
pulls the agent cloud to the same configuration regardless of path, so use-
drift drives P to the same attractor node set. Ordered spectral gating is
therefore NOT a substrate-side memory channel in this harness; together with
D2/D2b (bearer-path history) the substrate channel now fails for both tested
history-injection routes. Remaining body-side candidate: D3 permanentized
fatigue (acts on engine dynamics, not on bearer-path or gate order).

STRONGER SCOPE QUALIFICATION 2026-12-05 (ChatGPT share audit, verified by
code + math): the D4 gate was likely a NO-OP INTERVENTION, not merely
washed out. Post-convergence the drive eff = c_i * s_i = 1 for all i (acc
1.000 from ~step 360, and both gate windows open at >=600). Every graph
Laplacian satisfies Lc @ 1 = 0, hence (Lc + I)^-1 @ 1 = 1: the constant
mode is a fixed point of the gate. So gating a converged drive cannot
change it at all — byte-identical arms including the ungated arm are the
expected outcome of a vacuous intervention, not evidence about substrate
memory. What D4 actually establishes: (i) reproduction of D2's attractor
convergence (P1 disp = 0 for ALL arms); (ii) the specific late-window
spectral gate is identity on the converged drive. The gate-order question
stays OPEN pending a pre-convergence-gated arm (window opening before the
bearer commits) plus an in-run measurement of ||eff_gated - eff|| > 0.
If such a run still gives disp < 0.05, the convergence explanation is
confirmed with the intervention verified active.

## 5.48 D3 permanentized body-side fatigue (2026-12-05) — NULL-convergence; D-series substrate channel closed

Pre-registration: `d3_permanent_fatigue.py` commit `85e4d65` (amended before
commit: primary regime switched to plastic SIGMA=inf after the smoke run
re-hit the D2 timing confound — frozen SIGMA=1500 consolidates ~step 220,
before damage at 500). Run `proc_cd652a8ac430`, `D3_EXIT 0`; log
`outputs/d3_log.txt`, json `outputs/d3_fatigue.json`.

Design: history written into the BODY itself — at step 500 a fixed 20% agent
subset permanently drops to gain g_i = 0.25 (engine drive scaled by g; never
recovers). Primary regime plastic (never freezes). H1 clean vs H2 damaged,
same body/engine seeds; probes on fresh engines (g=1) test what development
left in P and c.

Results (all 3 bodies, accA = accB = 1.000 — enacted bearer re-converges
through body damage):
- P1 SUBSTRATE-MEMORY: 0/3. disp 0.0080-0.0081 (< 0.05 gate). Permanent
  damage leaves a small residual trace (order of D2b's 0.0177) but no
  individuation.
- P2 SUBSTRATE-SPECIFIC HOSTING: 0/3. cross_pen = 0.0019 (gate 0.05).
  Substrates built under different body histories host each other's bearer
  equally well.
- P3 bearer-locality control: 3/3 (T2 fit 0.858).
- Timing control: frozen-regime disp = 0.0000 exactly (damage arrives after
  consolidation and cannot move the substrate).

D-SERIES CLOSURE (D0 §5.44, D1 §5.45, D2/D2b §5.46, D4 §5.47, D3 §5.48):
substrate-side developmental identity FAILED for every history-injection
route tested in this harness family — bearer-path history (D2), maximal
plasticity/no consolidation (D2b), gate order (D4), and permanent body-side
damage (D3). Common mechanism: attractor convergence — the bearer endpoint
(c*signs fixed point) determines the terminal cloud configuration, and use-
drift drives P to the same attractor node set regardless of path; residual
path differences (0.008-0.018) stay an order of magnitude below individuation
scale. Developmental identity in this regime is carried by the BEARER RECORD
(D1 positive, 3/3; D2 P2/P3 positive); the substrate is a convergent organ,
not a memory. Substrate-side individuation, if achievable at all, requires
dynamics without such a bearer-determined attractor — e.g. the competitive
engines of §5.39, whose missing ingredient now has a negative constraint:
permanent body damage is NOT sufficient when a bearer attractor exists.

CLOSURE AMENDMENT 2026-12-05 (share audit): the closure stands for the
routes with verified-active interventions — D2b (open plasticity), D3
(permanent gain damage), and the D5 foreign-engine transfer. Two route
negatives are re-scoped per their sections: D2 ran on a fatigue-memoryless
engine (§5.46 qualification) and D4's gate was identity on the converged
drive (§5.47 qualification). OPEN substrate-side routes, untested: (i)
developing substrate on a fatigue-bearing engine, (ii) pre-convergence
gating with verified drive change, (iii) history written into EDGE weights
(co-evolving W_t) rather than node positions, (iv) identity readout via
response-to-novel-perturbation rather than final-geometry displacement.

## 5.49 D5 missing-ingredient test: per-agent permanent fatigue does NOT transfer the Law (MECHANISM_NOT_CONFIRMED; competitive line CLOSED)

Pre-registration bba1d6c (protocol + gates before scoring). §5.39 named
"per-agent x per-subject fatigue memory with first-arrival steering
(history-bearing rival removal)" as the candidate missing ingredient
explaining why foreign competitive engines are gap-blind. D5 adds that
channel to the variant-D density-discount engine, code verbatim except
the fatigue-state arm, identical apparatus (600-cell full vs del1_s3
d3=103, 24-cone grid, N=128, STEPS=3000, FIRST=500, DT/GAMMA/SIG as
5.39, seeds 9201-9203) and IDENTICAL gates (LAW_COPIED iff
M(full)<0.30 and M(del1_s3)>0.70; NOPREF>0.7 delimits).

Arms (beta in {2,10,50} unless noted), full-M / del1-M / dM:
  global_ema (b10, variant-D reproduction): 0.014/0.015/+0.001
  global_perm (permanence alone, collective): 0.025/0.027/+0.002,
    0.024/0.029/+0.005, 0.021/0.026/+0.005
  agent_trans (per-agent, no history): 0.079/0.078/-0.001 x3 beta
  agent_perm (the named candidate): 0.088/0.092/+0.004,
    0.082/0.083/+0.002, 0.085/0.085/-0.000
NOPREF M=0.085 at every arm (delimitation clean). All 10 arms
LAW_NOT_COPIED.

P1 controls (global_ema, agent_trans not-copied) PASS; P2 permanence-
alone not-copied PASS; P3 agent_perm COPIED at >=1 beta FAIL ->
VERDICT_D5: MECHANISM_NOT_CONFIRMED. agent_perm does raise M(full) to
noise-floor level (0.085-0.088 vs 0.014 for the shared-rho arms) —
per-agent history does change the dynamics qualitatively (agents no
longer anti-concentrate) — but produces no gap cascade: dM at most
+0.004, two orders of magnitude below what would be needed to reach
the 0.70 del1 gate.

CROSS-MACHINE REPLICATION: run executed independently on X99 Linux
(alex-bone-X99, numpy 2.5.5, venv py3.12) — bit-identical M to three
decimals in every cell, identical verdicts (outputs/d5_x99_log.txt).
D5 is pure-numpy deterministic (RandomState) so the replication is a
true portability check, not a resample.

Scope consequence (pre-registered goalpost discipline, commit
bba1d6c: LAST competitive-engine experiment either way): the missing-
ingredient hypothesis is logged NOT CONFIRMED. The named channel is
not sufficient — a two-step history channel inside a static-nearest-
vertex competitive engine does not reproduce FourD's del1 cascade.
What FourD additionally uses remains unidentified (candidates that
remain: co-evolving preference geometry / substrate development under
fatigue, per-agent fatigue coupling to basin structure, first-arrival
steering with actual basin reassignment). The Law's confirmed domain
stays FOURD-CLASS FATIGUE-STEERED engines; generalization to
competitive selection in general remains UNCONFIRMED, not refuted.
No further competitive-engine variants will be run.

Artifacts: outputs/d5_log.txt (local, D5_EXIT 0), outputs/
d5_x99_log.txt (X99 lane, bit-identical), outputs/d5_fatigue_channel.json.

### 5.50-5.53 D6 round: the four audit-open substrate routes (2026-12-05)

Pre-registration 22b90f1 (d6_round.py, committed before scoring; smoke
amendments disclosed in header: eff-gating proven vacuous pre-run, and
arm-name KeyError fix with no scores lost). Harness as D-series: 600-cell
P0 19-node, bearer rule BETA=0.9 THETA=7 EPS=0.15, bodies 9401-9403,
SEED 9201. Local (5090) + x99 (A2): logs byte-identical (outputs/
d6_log.txt, outputs/d6_x99_log.txt; different GPU architectures, the
pipelines are float64-numpy-dominated so replication is exact anyway).

5.50 D4b -- DRIFT-FIELD GATING: ORDER OF GATING WINDOWS, LIVE INTERVENTION
(NULL-convergence; and a mechanistic strengthening of the §5.47 amendment)
Pre-run smoke finding: gating the bearer DRIVE (D4's H=(Lc+I)^-1 on eff)
is vacuous at ANY window, not just post-convergence windows -- the D1
bearer rule re-converges eff=+1 in <20 steps (BETA=0.9/THETA=7: a
persistently-misaligned agent's e crosses -THETA at ~step 5; smoke at
t=50 showed eff already identically +1 and gate diff exactly 0). So D4b
gates the SUBSTRATE DRIFT field: per-node drift V_j = centroid_j - P_j
propagated through (Ln+I)^-1, Ln = Laplacian of the 4-NN chord graph of
current node positions; windows A [600,1000)+[2400,3400) vs B
[600,1600)+[3000,3400), identical 1400-step budget, order swapped.
Liveliness instrumented INSIDE the run: mean ||Vg-V||_F = 0.268 (A) /
0.311 (B) across bodies -- a genuinely active intervention (D4's was
silently ~0). Result: plastic |fitA-fitB| = 0.0000 for 3/3 bodies (fits
0.819 all arms), terminal disp(A,B) = 0.0000, frozen control 0.0000.
P1 0/3, P3 3/3 -> D4b_ORDERED_GATING NULL-convergence. With a live gate,
gate ORDER still does not individuate: plastic drift dynamics re-converge
to the occupied-centroid attractor regardless of when spectral gating is
applied. Route (ii) closed with verified intervention.

5.51 D6c -- DEVELOPING SUBSTRATE ON THE FATIGUE-BEARING ENGINE (NULL)
D2 verbatim except eng.fatigue preserved (resized only on node-count
change) -- closes the audit gap that D2/D2b developed substrates on a
fatigue-MEMORYLESS engine. Frozen SIGMA=1500, history A clean / B
bearer-lesion [500,1500) 20%. disp(P_A,P_B) = 0.0097/0.0097/0.0098 (gate
0.05), both acc 1.000, record agreement 1.000, nodes 19/19 both. ->
D6c_SUBSTRATE_MEMORY NULL-convergence. Native per-agent x per-subject
fatigue memory does NOT rescue substrate-side individuation. Route (i)
closed with the audit's corrected apparatus.

5.52 D6b -- DEVELOPMENTAL DEGENERACY PROBE (degeneracy STANDS)
Readout-by-response on the D6c finals: novel body s2=body_signs(9501),
fixed-record plastic perturbation (no bearer adaptation, ETA=0.01, 2000
steps, seed 9203; control second A-branch run seed 9204). Response disp
0.0133/0.0124/0.0121 vs noise floor 0.0009/0.0011/0.0012 and baseline
r0 0.0097-0.0098: response differences exceed the floor ~10x but fail
the 0.05 resolution gate; bearer-adaptive variant 0.0154/0.0139/0.0167
same story. R1 0/3 -> D6b_DEGENERACY_STANDS. Near-identical terminal
geometries are also near-identical in perturbation response: no
degeneracy to resolve at this apparatus. Route (iv) closed as tested.

5.53 D6a -- HISTORY WRITTEN INTO EDGE WEIGHTS (POSITIVE: first
substrate-side history retention; but functionally inert)
Geometry FIXED P0 by construction; memory on the 4-NN chord graph over
the 19 nodes (45 undirected edges); permanent Hebbian co-activation W[i,
j] += co_i*co_j/N^2, NO decay; history A clean / B lesion [500,1500) 20%.
E1 EDGE-MEMORY: normalized dW(A,B) = 0.0795/0.0830/0.0804 vs same-
history seed-noise control dW = 0.0239/0.0224/0.0199 -> separation ratio
3.3-4.0x > 2x gate, accs 1.000 -> E1 PASS 3/3, D6a_EDGE_MEMORY
POSITIVE. Developmental history IS durably written into substrate
connectivity even when terminal geometry individuation fails (§5.46,
D6c): the injection route D2-D5 never touched works.
E2 FUNCTIONAL READOUT (bearer relevance): strength-weighted prefs
Pw = P0*(1+2*rowL1(W)) -> |fit(c_A,W_A) - fit(c_A,W_B)| = 0.0013/
0.0018/0.0017 (gate 0.02) -> E2 FAIL 0/3; weighting by W also DEGRADES
own fit (0.778 vs 0.858 plain). The edge record exists but does not
feed back into bearer competence under this readout form.
Combined reading: connectivity can STORE history independently of
geometry (a substrate-side record), while the bearer remains the
unchanged party -- "the bearer is not the thing changed" extends to the
edge-weight carrier. Whether a bearer could be CONSTITUTED by W_t
(co-evolving W steering subsequent development, not post-hoc readout)
is the natural next pre-registration, not yet run.
Caveats (pre-registered scope): E2 readout is one chosen form
(preference-strength scaling); E1's W is an occupancy-statistics record,
not an attractor-shape record; permanent-accumulation regime (no decay)
was the chosen damage analogue.

### 5.54 D7: bearer constituted by the co-evolving edge substrate (NULL)

Pre-registration c6b10b2 (d7_w_substrate.py, committed before scoring).
D6a regime (fixed P0 geometry, 4-NN chord graph 45 edges, permanent
Hebbian co-activation, no decay, fatigue preserved, bodies 9401-9403,
SEED 9201) but the loop is CLOSED: prefs fed to the engine every step
are strength-weighted by the CURRENT edge memory, prefs_t = P0*(1 +
KAPPA*Wrow_t), KAPPA=1.0 (scale in [1,2]) -- W_t steers development
while development writes W_t. Arms: A clean steer / B lesion
[500,1500) 20% steer / C seed-9205 same-history control steer / D,E
steer=False D6a replicas (attribution). Gates fixed pre-run: G0
liveliness mean ||prefs-P0||/||P0|| > 0.05; carrier prerequisite as
D6a E1; G2a record individuation ham(c_A,c_B) > 0.02 and > 2*
ham(c_A,c_C); G2b functional |fit(c_A;W_A)-fit(c_A;W_B)| > 0.02 and
> 2x same-history control gap. POSITIVE iff carrier AND (G2a or G2b)
for >= 2/3.

Result: G0 liv 0.4463 (local) / 0.4477 (x99) -- loop genuinely live.
Carrier OK 3/3: dW(A,B) = 0.0596/0.0579/0.0602 vs control 0.0216/
0.0208/0.0234. P1 PASS: steering AMPLIFIES edge-memory separation vs
steer-off (0.0579-0.0602 vs 0.0480-0.0482, ~24% larger, 3/3) -- the
closed loop is a better recorder. But bearer channels are dead:
ham(c_A,c_B) = 0.0000 and ham(c_A,c_C) = 0.0000 (3/3) -- the enacted
bearer record is identical across histories AND seeds; G2a FAIL 0/3.
G2b: fit gaps 0.0008/0.0007/0.0009 vs control gaps 0.0008/0.0008/
0.0009 -- at noise level; FAIL 0/3. Attribution control:
ham(c_A,c_D) = 0.0000 -- even turning the loop on/off does not move
the record. -> VERDICT_D7: D7_NULL (carriers+G2 0/3). P2 CONFIRMED:
D6a bearer-inertness is loop-robust.

Reading: even when the substrate's stored history ACTIVELY steers the
dynamics (liveliness 0.45), the bearer attractor washes history out of
the enacted record -- steer-amplified storage (P1) and bearer
individuation (G2) dissociate cleanly. The substrate-side closure of
§5.48/§5.50-5.52 returns at full strength WITH the D6a storage result
standing: the substrate stores better inside the loop, and the bearer
still does not care. "The bearer is not the thing changed" now holds
under the strongest substrate-side construction attempted (scoped by
§5.55: the steering readout is row-sum weighted degree; full-matrix
coupling untested).

Replication: local (5090) + x99 per pre-registered criterion (verdicts
identical; fits/dW within +/-0.02): bodies 9402/9403 bit-identical,
body 9401 deviates <= 0.0027 (steer-sensitive loop amplifies float32
GPU nondeterminism; steer-off arms identical). Artifacts: outputs/
d7_log.txt (D7_EXIT 0), outputs/d7_x99_log.txt, outputs/
d7_w_substrate.json.

### 5.55 External audit of the D-series packet: four adopted scope corrections (2026-12-05)

ChatGPT reviewed the committed review packet (D_SERIES_FINDINGS.md,
commit 340e4af), RESULTS through §5.54, and the d6_round.py /
d7_w_substrate.py implementations plus raw d7_w_substrate.json
(shared chat, link redacted; no simulations rerun, repo untouched).
Triage against committed artifacts — four corrections ADOPTED, no
verdicts changed:

1. D7 READOUT INTERFACE (code-verified). The closed loop reduces the
   edge matrix to weighted degree before steering: d7_w_substrate.py
   lines 165-166 `nrm = Wmat.sum(1); Pt = P0*(1+KAPPA*nrm)`. Two
   substrates with identical weighted degree but different edge
   structure are indistinguishable to the bearer. D7_NULL is therefore
   a null for the TESTED ROW-SUM READOUT, not for substrates whose
   dynamics depend on the full edge matrix. The §5.54 phrase "the
   strongest substrate-side construction attempted" is scoped
   accordingly: an interface-preserving construction (full L(W)
   coupling) has not been attempted.
2. D6a GEOMETRY (code-verified). D6a arms call run_dev_fatigue without
   a geometry freeze, so edge weights accumulated while nodes could
   drift and be added. The storage result is independently and cleanly
   supported by D7's genuinely fixed geometry (45 edges, 19 nodes,
   no drift channel).
3. D6b WORDING (log-verified). d_resp/ctrl = 14.8x/11.3x/10.1x
   (0.0133/0.0124/0.0121 vs ctrl 0.0009/0.0011/0.0012, outputs/
   d6_log.txt lines 29-31). History IS weakly readable from
   perturbation response; only the 0.05 effect-size gate failed.
   "Degeneracy stands" = below-gate, NOT exact equivalence.
4. CONVERGENCE DESIGN CONDITION (interpretive, applies to all bearer
   gates). The bearer rule is fit-to-body-sign: under both arms the
   enacted record is designed to converge to c -> s. Bearer-
   individuation gates (G2a/G2b in D7; analogous gates in D2/D3/D5)
   are therefore structurally blind to developmental differences that
   do not affect sign recovery. All bearer-side nulls are scoped to
   "history visible to a sign-recovery task". A three-way information
   taxonomy separates body identity (D1: demonstrated), historical
   identity (D6a/D7 storage: demonstrated), and RELATIONAL identity
   (open): competency requiring the particular developed connectivity.

Open route named by the audit (NOT yet pre-registered, so NOT run):
D8 candidate — relational substrate whose full connectivity enters
state evolution, x_dot = -L(W_t) x + F(x_t, b_t) with L = diag(W1) - W,
plus a task whose solution depends on the particular edge structure.
This reopens the substrate line only via a NEW pre-registration with a
different intervention class (interface-preserving coupling), not a
re-run of D7. Also outstanding from the prior audit: the first-moment
novelty-force decomposition for the Law of Absence remains untested.

### 5.56 D8: full-Laplacian interface coupling - carrier compressed below gate, no bearer verdict issued (2026-12-05)

Pre-registration `043d091` (module `d8_laplacian_substrate.py`, gates fixed
before scoring). Tests §5.55 correction #1 directly: replace D7's row-sum
diagonal readout with full-matrix graph-Laplacian action on the 19-node
prefs interface, `Pt = rownorm(P0 - 0.5 * Lhat(W_t) @ P0)`, `L = diag(W1) - W`,
`Lhat = L/max(deg)`. (Interface fact recorded in pre-reg: `u_t` is 128-subject
indexed, so the 19-node prefs matrix is the matrix-wise interface W can act
on; D7's `nrm = Wmat.sum(1)` readout is the diagonal special case of this
action.) Same apparatus/bodies/seeds/lesion as D7. New control S1:
degree-preserving edge-rewiring `W'_B` (weighted 2-swaps, row sums exact to
1e-10; achieved dW_rew 0.1856-0.1858) used in cross-evaluation probes.

Gates: G0 liveliness PASS (mean ||Pt-P0||/||P0|| = 0.1122/0.1120/0.1122 for
bodies 9401/9402/9403). P1 CARRIER FAIL at the absolute gate:
dW(A,B) = 0.0494/0.0497/0.0499, missing the pre-registered 0.05 threshold by
~1% on all three bodies (the ratio component passed ~10x:
dW_ctrl = 0.0053/0.0050/0.0047). Pre-registered verdict:
**D8_NULL-INTERVENTION - carrier not certified, no bearer verdict issued.**
The relational-identity question at the full-matrix interface remains open;
this run does NOT reconfirm D7_NULL. x99 REPLICATION CONFIRMED
(`outputs/d8_x99_log.txt`): identical verdict D8_NULL-INTERVENTION,
P1 0/3, dW = 0.0488-0.0490 vs local 0.0494-0.0499 (max dev 0.0011 <<
tolerance 0.02); bearer gates all zero on x99 as here.

Mechanistic observation (not gated, from the same verified log): full
Laplacian coupling COMPRESSES both channels of W-divergence - history
separation dW(A,B) fell from D7's 0.0569-0.0602 to 0.049, and seed noise
dW(A,C) fell from 0.0208-0.0241 to ~0.005, a 4x stronger contraction of the
noise term. Consistent with Laplacian flow acting as a consensus
synchronizer: mean-field smoothing of prefs suppresses idiosyncratic
(seed-driven) drift in the activity that writes W, more than it suppresses
lesion-driven history. Separation-to-noise RATIO improved ~4x (D7 ~2.5-2.9
to D8 ~9.4-10.5) while the absolute level dropped below gate.

Reported but not scored (carrier gate failed, so bearer-side reads are
descriptive only): all full-interface cross-fits identical at 0.8503
(fit(c_A;W'_B) = 0.8489, g_rew 0.0014); all record hamming distances 0.0000
including ham(c_A,c_D) - the lap-loop itself moved the record zero times;
the D7-form diagonal probe diagnostic reproduced D7's picture
(0.7844-0.7848, gap ~0.0004).

Next-step options (candidates only, none pre-registered): (a) strengthen the
history-writing channel under full coupling (lesion depth/duration or LAM
sweep) to certify dW > 0.05 at the matrix interface; (b) couple via the
history-dependent part of W without the deg.max normalization, which gives
near-zero-W steps full-magnitude kicks and is a plausible source of the
compression; (c) per-body process sharding for seed sweeps (see CPU-bound
lane note: single-engine loops are launch-overhead bound, CPU >= GPU 3.5x
measured 1.06 vs 3.67 ms/step).

Replication: x99 relaunched (torch-cpu venv rebuilt at ~/research/torchvenv
after the D7-era venv was cleaned; matplotlib added to the import chain);
criterion identical verdicts, per-cell agreement +/-0.02. Log:
`outputs/d8_x99_log.txt` (pending at write time).

### 5.57 D9: certified carrier at the full-Laplacian interface - bearer null is interface-robust (2026-12-05)

Pre-registration `5964091` (`d9_history_certify.py`). Exactly two deltas
from D8, both implied by the §5.56 synchronizer mechanism: lesion
strengthened to 35% eff-flip on [400,1900), and coupling gain lowered
LAM 0.5 -> 0.35. Gates, probes, S1 control and verdict table identical to
D8. Pre-committed closure clause: if P1 fails again, the full-coupling
interface route closes with two near-misses and no tuning retries.

P1 CARRIER CERTIFIED 3/3: dW(A,B) = 0.1267/0.1269/0.1271 (2.5x the 0.05
absolute gate) with dW_ctrl = 0.0047-0.0053, i.e. separation-to-noise
ratio 24-27x — the strongest carrier signal ever measured in the D
series (D7's best ratio was ~2.9x). G0 PASS (liv 0.0768-0.0770). S1
rewiring control live (dW_rew 0.1814-0.1824).

Bearer gates SCORED (not descriptive — carrier certified):
ham(c_A,c_B) = ham(c_A,c_C) = ham(c_A,c_D) = 0.0000 on all three bodies;
all full-interface cross-fits identical at 0.8524 (including fit(c_A;W_B)
and fit(c_A;W_C)); fit(c_A;W'_B) = 0.8513 (g_rew 0.0011 << 0.02);
diagonal-form diagnostic reproduces D7 (0.7844-0.7845 / 0.7847).

Verdict: **D9_NULL (bearer-inertness robust to full-matrix interface).**
With the carrier certified at 25x noise margin at the full-matrix
interface, the enacted bearer record remains identical across history,
seed, and loop-on/off. Strength contrast with §5.54: D7's null rested on
a degree readout with ratio ~2.5-2.9x; D9's null holds with full L(W)
coupling and a 25x margin. This is the strongest realization to date of
the packet-review closing claim: something can be changed by its
history, retain it, and act through it, without those particular changes
being necessary to its identity.

Scope conditions on this null: (1) the competence measure is still
fit-to-body-signs, and the bearer rule converges c->s by design (§5.55
#4) — D9 does NOT close a TASK-based relational-identity demonstration;
(2) the packet-review "decisive experiment" (a task whose solution
depends on the particular connections) is not yet built — it requires a
bearer measure not reducible to sign recovery; named as candidate only,
not pre-registered; (3) x99 REPLICATION CONFIRMED
(`outputs/d9_x99_log.txt`): P1 3/3, dW = 0.1259-0.1262 vs local
0.1267-0.1271 (max dev 0.0011); all bearer hammings 0.0000 identical;
cross-fits 0.8520 vs 0.8524 (dev 0.0004); seed-noise control somewhat
higher on x99 (0.0096-0.0108 vs 0.0047-0.0053, within tolerance; carrier
ratio still ~13x there); identical verdict D9_NULL. x99 torchvenv needed
matplotlib + scipy + scikit-learn/pandas added to the import chain.

Interface-line closure per pre-registered clause: the full-coupling
interface route is CLOSED (D8 near-miss + D9 certified null). Any further
relational-identity attempt requires a NEW intervention class —
task-based competence — not further interface tuning.


## 5.58 D10: task-based bearer x substrate transplant — D10_NULL_RELATIONAL (2026-12-05)

D10 is the pre-registered task-based relational test the D9 closure
clause required: a bearer measure NOT reducible to sign recovery.
Pre-registration: git `7287048` (module `tegmark_bridge/d10_relational_task.py`
+ locked thresholds/verdict ladder in `D10_DESIGN_NOTE.md`). Smoke runs
(reduced DEV/EPISODES) were never scored; scored run uses registered
defaults DEV=2000, EPISODES=300, EVAL_EP=10, SEEDS 9801-9805.

Design: graph-native control task. Substrate W_t evolves by shared
drives with Hebbian+leak dynamics (BETA_H=2e-4, DECAY_W=5e-4, W<=4);
body B receives one critical-period goal-region lesion at t=0.4*DEV
(target node and its 1-hop support ring: every support edge rescaled
by U[0.3,3.0]); body C = clean control, independent drives. Signal
injection task x_{t+1}=0.80(x_t - ETA*L(W_t)x_t)+e_a with target
injection forbidden; reward = energy at the goal node. Learner class:
softmax bandit over STATIONARY single-injection actions with OUTCOME
access only (never edge weights), frozen at evaluation. Decisive
measurement: frozen own-pair vs crossed-pair bearer x substrate
competency matrix; degree-preserving rewire control; independent
same-substrate replication; untrained baseline. Structural cull rule
(pre-task): goal node with <2 W0-support edges — pair 9803 culled.

Carrier stage PASSES: dW = 0.0690/0.2266/0.0521/0.1148 vs seed-noise
dW_ctrl = 0.0100/0.0099/0.0064/0.0108 (ratios 6.9x/22.9x/8.1x/10.6x);
liveliness 0.2537-0.2700 all bodies. Task is obligate: informed mean
competency 0.3994 vs generic baselines 0.0670 (fixed 0.0823,
round-robin 0.0831, greedy-no-lookahead 0.0357 — all far below);
untrained 0.0249-0.0762. Z2: informed-action TV across pair = 1.0
all pairs — informed strategies are body-dependent.

DECISIVE R1 FAILS: own-pair mean 0.3783 vs crossed-pair mean 0.3191,
margin 0.0592 < locked 0.08; per-pair own>crossed fails on 2/4
eligible pairs (pair sums, from logged own/crossed values):
9801 0.5499 vs 0.5987 (reversal: piB underlearned on its own body,
own 0.1618 vs informed 0.2164, while scoring 0.3823 crossed on A);
9802 0.8587 vs 0.4087 (clean 2.1x relational positive);
9804 0.6946 vs 0.6225 (mild positive);
9805 0.9229 vs 0.9229 (exact tie — lesion did not change which
stationary action is optimal despite informed-histogram divergence).
Verdict: D10_NULL_RELATIONAL.

Prediction outcomes (pre-registered): P1 (own>crossed) FAILS at the
locked margin. P2 (rewiring collapses competence) FAILS — mean rewire
ratio 0.894 >= 0.80 survives (per-pair ratios 0.100/0.986/1.302/0.977:
only 9801 collapsed; learned stationary-action value is largely
preserved under degree-preserving rewiring on this task). P3 HOLDS:
bearer policies trained on different bodies differ measurably — mean
policy_rel_dist 0.4416 (range 0.1966-0.5683) — the first non-zero
bearer-side inter-body difference in the D-series (contrast D9
hamming 0.0000), but policy individuation did NOT translate into
functional individuation of frozen competence.

x99 REPLICATION: byte-identical — `outputs/d10_x99_log.txt` diff vs
local stdout over all body/eligible/SUMMARY lines: zero differences;
identical verdict D10_NULL_RELATIONAL.

Scope: null at the tested configuration. Action-level body-dependence
of the OPTIMAL stationary policy was not enforced by the lesion (9805
tie), and single-learner variance (9801) is material at 4 pairs. The
result does not refute relational identity; it shows the tested
stationary-action task class does not reliably make developed
connectivity bearer-load-bearing. Interface route closed (5.57);
this task-route configuration is likewise recorded null. Any
continuation (lesion-certified action-level body dependence,
multi-learner averaging, non-stationary policy class) requires a NEW
pre-registration (D10b candidate — not pre-registered).

## 5.59 D10 retrospective oracle: why the null decomposes (2026-12-05, diagnostic not a rescore)

External review (ChatGPT share, archived in vault; token redacted)
flagged four instrument issues; all verified against committed code:
(A) the D10 rewire moves whole edge weights (w1 onto one new pair, w2
onto the other), so weighted degrees of two nodes shift by w2-w1 when
w1 != w2 — the docstring's exact-preservation claim is wrong; the
delta=min(w1,w2) swap (as in D9) is the fix. (B) rew_ratio divided a
single bearer's rewired score by both bearers' own-mean; recomputed
matched (own_rewired / own[0] per pair): 0.0709 / 0.9979 / 0.9234 /
0.9034, mean 0.7239 — the aggregate 0.894 'rewiring survives'
conclusion is not secure. (C) informed oracle is a 3-step-lookahead
non-stationary solver, not the learner's stationary action class.
(D) policy_rel_dist lacked a same-substrate learning-noise control.

Zero-training retrospective on archived substrates/policies
(d10_oracle_retro.json): exhaustive enumeration of all 23 permitted
stationary injection actions on each archived WA/WB, plus the linear
closed form J_W(a) = e_r^T (I - A)^-1 e_a, A = 0.8(I - eta L(W)).
Analytic and enumerated rankings agree exactly (min corr 1.0 on all
pairs). Pair-by-pair decomposition of the aggregate null:
- 9801: NO action flip (argmax 23 on both bodies), G_oracle = 0.0,
  oracle_adv = 0.0 — the lesion reconfigured connectivity without
  changing task optimality; the task admits a shared-action escape;
  observed -0.024 own-minus-crossed is pure learner noise (piB regret
  0.0546).
- 9802: flip (2 vs 11), G_oracle = 0.106, oracle_adv = 0.2396;
  learners near-oracle (regrets 0.034 / 0.053); realized 0.4294 vs
  0.2044 — clean relational positive, matching the oracle prediction.
- 9804: flip (10 vs 4) but G_oracle = 0.0138, oracle_adv = 0.0361 —
  both learners played their per-body oracle action with ZERO regret
  and still could not exceed the margin: task-side weak necessity,
  not learner failure.
- 9805: flip (5 vs 7), oracle_adv = 0.1053 (> 0.08 margin) but
  piB locked onto the shared action 5 (regret 0.0323) — learner-side
  exploration failure; the exact tie was lock-in, not absence of
  signal.
Reviewer's policy-distance control PASSES: cross-body policy distance
0.52 / 0.48 / 0.57 / 0.20 vs same-body independent-learner control
0.21 / 0.18 / 0.20 / 0.13 — substrate-induced policy separation
exceeds ordinary learning variability on all 4 pairs; P3 stands with
the control in place.

Net reading: D10_NULL_RELATIONAL stands unmodified, but the aggregate
null decomposes into 1 structural-escape pair + 1 weak-necessity pair
+ 1 learner lock-in pair + 1 clean positive pair. The task-necessity
oracle (analytic or enumerated) is adopted as the graph-native
calibration analogue of Constitutive GPT's information-bound
calibration: any D10b must PRE-TASK gate each pair on certified
argmax flip and oracle_adv >= pre-registered margin, use multiple
learners per body with exploration adequate to escape shared-action
lock-in, and use the delta-min degree-preserving rewire with matched
ratios. L5 audit-path query from the reviewer resolved: corrected
receipts live at harmonic-field-consciousness root AUDIT_NOV2026.md
and paper/l5_*.md (not probes/results/).


## 5.60 D10b: oracle-gated relational test — POSITIVE, degree-mediated (2026-12-05)

Pre-registration `e4e3c7d` (three registered deltas only, per §5.59
diagnosis: B1 pre-task stationary-action oracle gate with GATE_ADV=0.08
and argmax-flip requirement over fixed candidate seeds 9801-9810; B2
three learners per body + epsilon-greedy 0.25; B3 delta-min
degree-preserving rewire with matched denominators). Scored defaults
as D10 (DEV=2000, EPISODES=300, EVAL_EP=10).

Gate at scored scale reproduced the §5.59 retro exactly on the
overlapping seeds (9801 no-flip FAIL, 9802 adv 0.2396 PASS, 9804 adv
0.0361 FAIL, 9805 adv 0.1053 PASS) and newly admitted 9806 (0.1071),
9807 (0.0894), 9810 (0.0864); 9808/9809 no-flip FAIL; 9803 culled.
5 gated pairs >= required 3. Instrument validated by pre-run agreement.

RESULT: R1 PASS — first certified bearer x substrate RELATIONAL
IDENTITY in the D-series. own_mean 0.4203 vs crossed_mean 0.3089,
aggregate margin 0.1114 >= locked 0.08, and every gated pair strictly
own > crossed (per-pair margins 0.2309 / 0.0351 / 0.0976 / 0.0596 /
0.1337). Untrained 0.0453 << own (own_beats_untr). Policy-distance
control passes on every gated pair (cross-body 0.21-0.43 vs
same-substrate learner control 0.11-0.20). Realization efficiency
mean 0.8845: learners captured ~88% of the oracle-certified task
headroom; the §5.59 lock-in failure mode is largely fixed (9805
margin now positive 0.0351, eff 0.333 — one B-learner still locked
on the shared action 5; 9810 eff 1.547).

ATTRIBUTION (registered, not post-hoc): matched rewire ratios
0.9876 / 1.0000 / 0.9234 / 1.0028 / 0.9996, mean 0.9827 >= 0.80 ->
D10B_REL_POSITIVE_DEGREE_MEDIATED. Frozen greedy competence survives
delta-min degree-preserving configuration rewiring essentially
intactly: the developed connectivity that bearers are relationally
bound to rides on the weighted-degree/coarse distribution, not exact
edge placement. Contrast D9, where the same class of rewiring
preserved SIGN recovery; here it preserves TASK competence — the
relational identity is of the coarse weight distribution.

x99 replication: gate/body/summary lines IDENTICAL. Artifacts
d10b_log.txt, d10b_relational.json, d10b_artifacts.npz (all W matrices
and learner biases per C3), d10b_run_stdout.txt, d10b_x99_log.txt.



## 5.61 D10c: which coarse feature carries the relational competency? DEGREE-PLACEMENT CARRIER (2026-12-05)

Pre-registration `e595d05` before run; zero re-development (C3-clean): loads
archived D10b artifacts only (WA/WB + frozen learner biases; the 5 gated
pairs). Deterministic greedy eval reproduces D10b own-scores exactly.
Three rewire arms, matched denominators, HOLD=0.80 (registered ladder):

- **S delta-min degree-preserving swap (D10b arm reproduced):** mean ratio
  **0.9827**; per-pair values match D10b stored rew_ratio_match to 4
  decimals on all five pairs (internal consistency check passed).
- **E edge-exact weight scramble** (adjacency and global weight multiset
  held exactly by assertion; per-node weighted-degree placement scrambled,
  deg_rel_E 0.457-0.583): per-pair min(A,B) ratios **.2133/.043/.0929/
  .1107/.1192**, mean **0.1158** — collapse on 5/5 pairs.
- **N null rewire floor** (fresh weights + topology breaks): mean **0.7091**
  < 0.80 — instrument floor sensitive.

Verdict **D10C_DEGREE_PLACEMENT_CARRIER**: frozen learned competency
survives wholesale substitution of edge identities when weighted degrees
are preserved (0.98), but collapses to ~12% when the *same* adjacency and
*same* weight pool are re-placed onto different nodes (0.12). The stored
developmental information rides the per-node weighted-degree placement —
not adjacency, not the weight multiset, not the spectrum. Note E is more
destructive than N despite N also breaking adjacency and the multiset:
the sensitive coordinate is specifically where weight sits per node.
Descriptive: spectral rel-dist ranks N (0.113-0.414) above E (0.058-0.175)
while competence damage ranks opposite — spectral distance is a poor
summary of task-relevant substrate state.

Convergence with D7: D7 showed the trained readout could only extract
row-sum weighted degree; D10c shows the substrate-side competency itself
lives in weighted-degree placement. Two sides of one coin: degree is
simultaneously what the bearer learned to read and where the developed
substrate stores the task. Sharpened claim for the Bearer Theory 2.0
synthesis: developmental incorporation in this regime is a
degree-placement code, and the bearer individuation effect (D10b own >
crossed) is the bearer's fit to that code.

x99 replication: SUMMARY byte-identical (`d10c_x99_log.txt`).
Artifacts: outputs/d10c_carrier.json, d10c_log.txt, d10c_x99_log.txt.


## 5.62 D11 — persistence: frozen competency under deep degree-preserving substrate turnover (D11_PERSISTENCE_DEGREE_LOCKED)

Pre-reg `1ab49b8`. Question: does the D10b/D10c carrier support PERSISTENCE —
does frozen learned competency survive substantive substrate turnover while
the bearer keeps working, and is that survival bound to the degree-placement
carrier? Zero re-development (D10b artifacts + frozen learners only); the
five gated pairs; greedy evaluate, same denominators.

Instrument history (registered pre-scoring, smoke-only): node-replacement
turnover broke weighted degrees (deg_rel ~0.6) and was abandoned;
sparsification was rejected (9805 collapses to 0.03 in the sparse regime).
The exact delta-min 2-swap walk's support turnover saturates at 0.02-0.17
on dense developed substrates regardless of budget (few free non-adjacent
slots under exact degree preservation) — registered instrument limit;
depth is therefore measured as CHURN = valid swaps per support edge.
Mechanism: verbatim D10b B3 delta-min loop, attempt budget 3*r*m0 at
stages r = 1, 8, 64, 512 (r=1 = exactly the D10b budget).

Arms: T-DEV (bearer at work: development under the frozen mixture policy
between stages, total budget = D10b lifetime development), T-NO (turnover
only), T-X (matched-budget destroyer: whole weights relocated without
degree compensation).

Gates: R3a mean churn(T-NO, final) = 1.0962 >= 1.0 PASS (average support
edge weight fully relocated at least once); R3b T-NO r=1 reproduces D10b
stored rew_ratio_match with deviation 0.0 on all five pairs (exact
mechanism identity); R1 mean ratio(T-DEV) = 0.9273 >= 0.80 PASS;
R2 mean ratio(T-X) = 0.305 < 0.80 PASS.
Verdict: D11_PERSISTENCE_DEGREE_LOCKED.

Final ratios (r=512) per pair (DEV / NO / X): 9802 .8043 / .7687 / .0839;
9805 1.1512 / 1.0 / .658; 9806 .9253 / .9618 / .1482; 9807 .9056 / .9826 /
.0403; 9810 .8502 / 1.0011 / .5944. T-NO deg displacement exactly 0.0
(asserted); T-DEV deg displacement .56-.67 (development moves degrees).

Reading: at churn depth — every support edge's weight relocated on average
at least once, degrees exactly preserved — frozen competency on the
developed substrate is essentially intact (mean T-NO .9428). D10b's
"degree-mediated rewiring survival" was shallow (support turnover <= 0.14);
D11 shows it deepens correctly: survival is not an artifact of touching
few edges. With the bearer simultaneously developing under its own frozen
policy (T-DEV), persistence holds at mean .9273 while degrees themselves
drift substantially. Destroying degree PLACEMENT at matched attempt budget
(T-X) collapses competency to .305 — persistence is carrier-dependent,
and the carrier is the same degree-placement code D10c identified.
Descriptive: on 9802 — the pair where passive deep turnover did hurt
(T-NO .7687 < .80) — working development protected (T-DEV .8043 > T-NO);
on 9805 development under its own policy raised competency above baseline
(1.15). Activity-vs-passthrough difference is pair-local, not scored.
Descriptive: spectral rel-dist again mis-ranks (T-DEV spec .41-.71 with
competency intact; T-NO spec .02-.14): structure-distance is no proxy for
task state (third independent confirmation after D10c).

Bearer Theory status: this is the persistence row the 2.0 edition was
missing — competency of a developed bearer survives substantive material
turnover of its substrate carrier while the bearer remains at work, and
fails exactly when the carrier code (degree placement) is destroyed at
matched budget. Scope: five gated pairs, one task class, functional
competence only, churn ~1.1 (full weight pass over a stable support
skeleton), not wholesale node replacement; support turnover 0.02-0.17
is the instrument's reach under exact degree preservation.

x99 replication: pair+SUMMARY lines byte-identical (`d11_x99_log.txt`).
Artifacts: outputs/d11_turnover.json, d11_run_stdout.txt, d11_x99_log.txt.

## 5.63 External companion: CM wrap-event law = recordability variable of absence (2026-12-08, no new FourD sims)

Public lane https://github.com/vikingdude81/computational-metaphysics
(hidden-identification, periodized-Gaussian channel, lattice MLE, fully
pre-registered). Registered draws 200–219 (v2.1) and 300–319 (v2.2
follow-up) establish E = n·2Φ(−L1/2σ) as the single variable governing
whether an inaccessible-form boundary is recordable: E=27 → 20/20
detects; E=0.63 → 0/20 under stability-gated τ although 12/20 seeds
contain a genuine boundary event; E≈2e-5 → all apparent detections are
threshold artifacts (plane-null FPs vanish after τ recalibration;
attempt-1 QA1 failure disclosed, ns≥902000 frozen). Companion doc:
`CM_BRIDGE_2026-12-08.md`. Scope: identifiability-of-form only; no
bearer/presence transfer (per §5.55 fixes). Method import: never
calibrate a detection threshold against the same sample it scores
(QA1 split-half), and calibration namespaces strictly disjoint from
registered namespaces.
