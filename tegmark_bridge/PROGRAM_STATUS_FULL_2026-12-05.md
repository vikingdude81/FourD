# The FourD Program — Full Status Description
**Date: 2026-12-05. Repo: vikingdude81/FourD (private), branch `main`, all scripts in `tegmark_bridge/`, full experimental record in `RESULTS.md` (§5.1–5.35) and `LAW_OF_ABSENCE.md` (confidence ladder). Every number below is from executed runs with logged seeds; every experiment listed was pre-registered (hypothesis + gate written before scoring). Nulls and failures are preserved in RESULTS.md, not deleted.**

---

## 1. The question

Mathematical Platonism says mathematical structures exist and physical reality instantiates some of them. Tegmark's Mathematical Universe Hypothesis (MUH) pushes this to: reality *is* a mathematical structure. Neither position has ever produced a *measurable* consequence. This program asks an empirically tractable version:

> **Do specific mathematical forms have measurable causal power over the dynamics that run on them — and can that power be quantified, transported across measurement frames, and lost through deliberate absence?**

The working object is a **substrate**: a finite point-set embedded in a sphere S³ (e.g. the 600-cell's 120 vertices, the dodecahedron's 20 or 19 vertices, an antipodal 12-set) acting as a preference geometry for an agent population. The question becomes: which substrates can *host* persistent macroscopic form, what happens when vertices are removed, and does the resulting "hostability gap" survive independent engines, rotated measurement grids, and adversarial controls?

## 2. The apparatus (fixed across the whole program)

- **Engine (FourD):** N=128 agents, each a unit vector u_i ∈ S³. Each agent has a preference vector from the substrate point-set; steering drives u_i toward its preference under winner-take-all rivalry (each agent pulled by the nearest few preferences), with gradual fatigue, on a random interaction topology. Equations shipped in `universality_test.py`; variants built by source surgery so equations stay identical apart from the tested perturbation.
- **Measuring grid:** 24 macro-centers (icosahedral cone directions) on S³; the macro-basin occupancy distribution is the observation. Mean resultant **M** (order/aggregation), cap, Shannon entropy, basin share.
- **Noise floor:** 1/√128 ≈ 0.088 — occupancy concentration below this is indistinguishable from noise.
- **Substrate operations:** `full600` (120 vertices), `del1_sX` (one vertex deleted), `anti12`, `dodeca20`, `dodeca19`, multisets/weighted prototypes (T6b).
- **Seeds fixed per series; results pooled over seeds before verdicts.**

## 3. Methodological laws earned the hard way

1. **Grid-rotation rule (the "five collapses"):** any claim produced from one fixed measuring grid is provisional until the measuring grid is rotated. Five separate claims collapsed under rotated-grid re-audit (market dynasties included, §5.30). Rotational-invariant reporting (M-style statistics) is now mandatory for entity claims (E8 rule).
2. **Occupancy is grid × form, never form alone** (E8): basin occupancy mixes substrate geometry with measurement orientation.
3. **Events are two-sided:** positive and negative results both require pre-registration; a near-miss is recorded as a near-miss, no post-hoc threshold moves (E10 discipline, §5.33–5.35).
4. **No universality beyond tested substrates AND engine class** (§5.31 scar tissue).
5. **Absence is described mechanically, never agentically:** "effectively symmetry-broken at the tested engine conditions," never "deliberate."

## 4. The headline result: the Law of Absence (SCOPED)

**Measured effect:** deleting a *single* vertex from the 600-cell changes the engine's order dramatically: `full600` occupies its home basin at 0.093 (invariant M = 0.083 — at the noise floor: the perfect closed form is NOT concentrated in any macro basin — it is rotationally smeared), while `del1_s3` (one vertex gone) snaps to 0.768 share, invariant M = 0.936. **The absence of one vertex creates form where the complete form had none.** E7 established the effect dies only under *complete* restoration; E8 established that single deletions at different sites are rotationally *equivalent* invariantly (the effect is not a lucky location); Q8 mapped the engine-phase domain where it's valid; Q7a confirmed the deletion effect is the only invariant that survives across B4 re-audit.

**Scope (this is the crucial part, §5.31):** we built two *foreign* engines on S³ with the same 128 agents, same grid, same substrates — a Kuramoto-like mean-field coupling and a Vicsek-like top-8 alignment, each plus the same preference pull. Result: **the gap does not copy.** At any coupling K ≥ 0.1 the Kuramoto engine self-orders without any preferences (NOPREF M = 0.936–0.999 — DELIMITED, the engine supplies its own symmetry breaking), and at every K, M(full600) = M(del1_s3) *identically* (0.072/0.072 at K=0; 0.998/0.998 at K=0.5). Vicsek never orders at tested noise (M ≤ 0.167).

**Mechanistic reading:** the absence mechanism works through **rival removal inside winner-take-all competition** — deleting a vertex removes a rival attractor, and competitive selection redistributes occupancy. Alignment coupling has no competitive selection, so a missing vertex is a small local perturbation. **The Law of Absence is a law of geometry × competitive-selection dynamics, not of geometry + arbitrary dynamics.** Ladder row 9: SCOPED-REFUTED for alignment-coupling engines; open domain: other competitive-selection engine classes (replicator/softmax winner-take-all not yet run).

## 5. The observation lane: disclosure (first positive inverse result, §5.32)

Five prior collapses showed observation frames *hiding* forms. We ran the inverse: can an agent who never sees the substrate infer it from grid observations, and predict a never-observed interface?

**Design:** 8-substrate library (`full600`, `anti12`, `del1_s1..s4`, `dodeca20`, `dodeca19`); four fixed grids G1–G4; observations on G1–G3 only; **G4 withheld**. Inference agent owns the geometries and the simulator but not the target label; simulates each candidate on observed grids with a *different* seed (9202, not run-matching), argmin TV distance; then predicts G4.

**Gates and results:** D1 exact-label ID ≥6/8 → **8/8 PASS** (margins: del-family 1.3–2.5, dodeca 0.30, closed forms 0.043). D2 held-out G4 prediction ≤ 0.5× library baseline → **PASS by 25–500×** (TV 0.0015–0.017 vs baseline 0.36–0.79). D3 three observers beat one → **NULL (0/8)**: for a well-separated library, one view already identifies perfectly; multi-observer benefit is a confusability-regime effect, recorded as a scope condition. Notably the *unseen-form probe* `del1_s4` scored the best held-out prediction of the set.

**Meaning:** form-knowledge transfers across never-observed interfaces. Grids can both hide forms (five collapses) and disclose them (this pilot) — observation is a two-sided operator, measurable in both directions.

## 6. The bearer lane: developmental identity (E10, §5.33–5.35, the newest and most surprising)

**Question (from Bearer Theory, our parallel philosophy program — kept as bridge, not merge):** can an agent population *develop a record of its own body* such that the record, not the structure, carries the form? Prior attempts (E9/E9b) used scalar body knobs and were null: uniform policies survived homogeneous bodies — scalar knobs cannot foreclose structural identity.

**E10 design (heterogeneous body, foreclosure by construction):** each of 128 agents has a fixed body sign s_i ∈ {±1}, random half flipped to −1 (preference *repellers*). The bearer holds a record c_i ∈ {±1}, initialized all +1; effective drive = c_i·s_i. Naive policy (c all +1) now means half the agents are repelled by their own preferences. Cells (all pre-registered):
- C1 naive on foreclosed body (expect collapse), C2 open-body control
- C5 transplant the **same-body** learned record; C4 transplant a **wrong-body** record
- C3 adaptation *during* the run: hill-climb one c_i flip per interval, keep iff paired-probe M improves (paired = common random numbers, same policy, less measurement noise)
- C6 apply the learned record to a body with 25% of signs flipped (body-attachment test)
- Calibration gates first: open naive M > 0.7, repeller naive M < 0.30 — **passed 3/3 seeds** (0.936 vs 0.029: the heterogeneous body forecloses the structural route by construction).

**Three iterations, one honest series:**
- **E10 (`48a09e9`):** C5 = 0.57–0.59, C3 = 0.34–0.41, C6 = 0.16–0.28. Gate failed. Two diagnosed causes: (1) **C4 wiring bug** — the wrong-body record was scored against its own training body (artifact); fixing it is restoring pre-registered intent, not moving goalposts; (2) learning budget too small for unpaired probes.
- **E10b (`73313e7`):** C4 fix + paired probes. **Record-specificity discrimination is clean: C5 = 0.586/0.569/0.586 vs C4 = 0.029/0.078/0.029 — a 20× separation by record-body match alone.** Same record, different body → total collapse to naive. C3 still 0.35–0.41 (learning budget).
- **E10c (`fc6ab5f`, budget only: 3× adaptation events, longer probes; gates identical):**
  - C5 same-body record: **0.832 / 0.834 / 0.876 — PASS all bodies**
  - C4 wrong-body record: **0.033 / 0.029 / 0.078 — PASS all bodies**
  - C3 adaptive: **0.644 / 0.657 / 0.713** vs bar 0.7 → 2/3 miss by 0.04–0.06
  - **DEV_IDENTITY strict gate: NEAR MISS — 5 of 6 conditions pass.** Recorded as near-miss; no further threshold adjustment.

**The unexpected discovery:** learned-record accuracy vs C5 showed the hill-climber converges to a **near-uniform effective sign**: either c ≈ s OR a **consistent global inversion** c ≈ −s (reported accuracy 0.03–0.06 on two bodies yet C5 = 0.83+). Both host a concentrated form because the dodeca19 substrate is near-antipodally symmetric: uniform repulsion assembles the **reflected** form. The learner discovers a *global gauge solution* (one sign flip of the whole record) instead of 64 individual repairs. The developed record is defined only up to a global sign — a nontrivial statement about what developmental identity can and cannot determine.

**Status:** record-specificity and body-attachment are demonstrated; self-acquired incorporation is strongly supported (adaptive runs reach 0.64–0.71 from a 0.03 baseline — a 20× recovery earned inside the run) and nearly closes the pre-registered bar. The loop is stopped here deliberately.

## 7. What died (the discipline section — every program should have one)

- **Closed-form glory:** the completed 600-cell does NOT host macro form in its own frame (occupancy at noise floor; it is rotationally smeared). Form arises under *minimal damage*, not completion (E7/E8).
- **Market entity program:** E6/T6/T6b looked promising; Q7b showed scalar invariants degenerate on sparse drive; Q7c rotated-grid audit **demoted the market "dynasty" claim** — LOCKED dynasties failed rotated-grid retention (R1 2/29 = 0.069; R2 4/29 = 0.138). Market forms are data × grid-orientation interactions, not grid-independent entities. (An external audit also caught that our sign-scramble control was an isometry — PPᵀ = (PD)(PD)ᵀ, max diff 0.0 — so a claimed sign-control inference was expected-by-construction; corrected in §5.29a.)
- **T7/E2:** selection for hostability and the "immortal entity" turned out to be structure properties (18/18 across substrate pairs) — real, but attributable to geometry, not to any bearer or history.
- **E9/E9b:** adaptive foreclosure with scalar body knobs — logged nulls; motivated the E10 heterogeneous-body design.
- **B1:** identity lives in the structure, not the bearer (original transplant test) — the reason Bearer Theory's identity question had to be re-cast as E10's developmental record question.
- **D3 multi-observer null** (§5.32): extra observation helps only where forms are confusable.

## 8. Confidence ladder (from `LAW_OF_ABSENCE.md`, abridged)

| # | Claim | Grade |
|---|---|---|
| 1 | Minimal deletion creates macro form in competitive engine on 600-cell family | STRONG (multi-seed, rotated-grid invariant) |
| 2 | Single deletions at different sites are rotationally equivalent | STRONG (E8) |
| 3 | Effect survives transport across fixed grids of the same orientation family | STRONG (Q8 phase domain mapped) |
| 4 | Closed forms are rotationally smeared (occupancy at noise floor) | STRONG (E7, Q7a) |
| 5 | Grid can hide forms (five collapses incl. market dynasties) | STRONG |
| 6 | Disclosure: withheld forms identifiable, unseen interfaces predicted | STRONG for tested library (§5.32) |
| 7 | Fixed-grid market dynasties are grid-independent | RESOLVED-REFUTED (§5.30) |
| 8 | Multi-observer disclosure beats single-observer for separated libraries | DEMOTED (D3 null) |
| 9 | Law of Absence is universal over engines | **SCOPED-REFUTED for alignment dynamics (§5.31)**; open only for competitive-selection engine classes |
| 10 | Developmental record specificity (same-body ≠ wrong-body) | STRONG (E10b/c, 20×) |
| 11 | Self-acquired developmental identity at full bar | NEAR MISS (5/6, §5.35) |

## 9. Open questions (ranked)

1. **Foreign competitive-selection engines** (replicator dynamics / softmax winner-take-all on S³): does the absence gap copy into a *different* competitive engine class? This is the remaining domain of the Law.
2. **Degeneracy lemma:** formal claim that exact antipodal/symmetry-closed substrates produce occupancy exactly at the noise floor under rotation (the E7/E8 "smeared closed form") — representation-theory proof candidate, not yet written.
3. **The gauge solution of E10:** the learner's freedom to choose c ≈ s vs c ≈ −s is an observable *choice* with measurable consequences (reflected vs direct form). Is the reflected form distinguishable downstream? (First experiment candidate: asymmetric substrate where inversion is NOT a solution → forces individual repairs → tests true per-agent body knowledge.)
4. **Observer's Net synthesis** (identity vs manifestation vs measurability): the three lanes now have worked, citable results for a standalone paper without Bearer Theory's metaphysics.
5. **Confusability-regime disclosure** (redo D3 with near-twin substrates): does multi-observer power appear exactly where forms are confusable?

## 10. Reproduction

`git clone` the repo, Python 3.12 venv, torch+cuda. Key scripts (all in `tegmark_bridge/`): `t1_sas_census.py`, `d1_autopsy.py`, `e1_entity_watch.py`, `t7_selection.py`, `b1_transplant.py`, `e7_*.py`, `e8_symmetry.py`, `q7a_b4_invariants.py`, `q8_engine_phase.py`, `e9_foreclosure.py`, `q7b_e6_invariants.py`, `q7c_market_rotgrid.py`, `independent_engine_law.py`, `disclosure_inverse.py`, `e10_body_signs.py`. Outputs in `tegmark_bridge/outputs/*.json` with fixed seeds. RESULTS.md is append-only; corrections are appended as AUDIT sections, never rewritten.

## 11. What this is NOT (guard rails for reviewers)

- Not a claim that reality is a mathematical structure. It is a claim that **for one specified engine class, specific finite geometries measurably gate the emergence of macro form, and a single deliberate absence can create form where completeness had none** — with the engine-class scope written into the claim.
- Not a market-prediction program. The market results are negative (demotion), kept as the honest audit record.
- Not consciousness/bearer metaphysics. E10 is a measurable record-specificity experiment; Bearer Theory remains a separate document whose predictions this program tests, not a conclusion of it.
- Every positive claim has: pre-registration, seed lists, noise floor, a rotated-frame re-audit, and a named failure mode. If a reviewer finds a claim violating any of these, it should be demoted — that is how §5.30 and §5.31 happened, by our own hand.

---

## STATUS ADDENDUM (later, 2026-12-05): queue from this document all closed

Experiments added since the original description, all pre-registered
(gates in file docstrings) with logs+JSON in tegmark_bridge/outputs/:

1. §5.39 Foreign competitive-selection engines (variants C:
   capacity-limited WTA; D: density-discounted rival removal):
   both LAW_NOT_COPIED, M(full)=M(del1) identical at every strength.
   Law of Absence domain narrowed to FourD-class fatigue-steered
   engines; competitive-selection generalization UNCONFIRMED.
2. §5.40 Out-of-library disclosure: OL1 prediction PASS 4/6 (del2_1
   predicted 32x better than best library model), OL2 geometry
   recovery FAIL 0/6. Interface-level and form-level disclosure are
   separate capacities.
3. §5.41 E11 chiral substrate + gamma instrument: instrument works
   (gamma ~ ±0.9) but gauge SURVIVED under M-payoff. The c~s / c~-s
   equivalence class is a property of the PAYOFF functional
   (M = |mean| is reflection-invariant), not of substrate symmetry.
4. §5.42 E12 orientation-defined fitness (fit = M*max(gamma,0)):
   DEV_IDENTITY3 POSITIVE. Gates 3/3 bodies, literality 3/3 (learned
   record matches hidden body at 0.945-0.969 accuracy; inverted gauge
   mate scores fit=0). Changing ONLY the payoff flipped selection from
   gauge-equivalent (E11: 0.055/0.945/0.031) to literal (E12:
   0.969/0.945/0.945) with unchanged competence levels.
   Recurring pattern: frozen final competence passes (6/6 in E10c-
   E12), learning trajectory lags (credit-assignment bottleneck).

Paper scaffolding: PAPER_OBSERVERS_NET.md (claims-vs-scope table,
negative rows included) and LEMMA_degeneracy_notes.md. Bearer Theory
insertion queue: K-M updated with E12 correction (see
harmonic-field-consciousness/paper/bearer_theory_proposed_insertions_fourd.md).

Net position: identity-carrier claim now runs record-modulo-gauge
(under magnitude payoff, E10c/E11) -> literal body knowledge (under
orientation-defined payoff, E12). The Law of Absence remains scoped
and its missing-ingredient question (history-bearing per-pair rival
removal) open.

---

## Addendum 2026-12-05b — D0/D1 complete (RESULTS §5.44-§5.45)

D0 (re-analysis, zero sims): old lesion/path suites support path-dependent
STATE differentiation (F=1795/1796 incl. lesion response) but their
"recovery" signal is fatigue elasticity at lesion offset (t=2998-3000,
9/10). No instrument in those suites could detect constitutive change;
prior persistent-deficit wording reclassified.

D1 (enacted developmental identity): POSITIVE 3/3 bodies. The bearer
record is now self-grown (proprioception + eligibility trace +
consolidation threshold; no external learner/probes/hidden-body access)
with literal body knowledge (acc 1.00/0.98/1.00 under 15% noise),
specificity (wrong-body 0.0, gauge-mirror 0.0), and permanence (frozen
record holds 2000 steps). D1a logged as parameter spec bug (threshold
beyond trace saturation). G4 ablation: threshold load-bearing for
permanence, not acquisition (33,198 vs 293 post-convergence flips).

Revised net position: the developmental gap between the two bearer
formalisms (audit §5.43) is closed on the RECORD channel. Open now:
(1) D2 developing substrate — does hostability depend on substrate
history; (2) D2-T transplant battery T1-T5 — does identity reside in
bearer, substrate, or the relationship; (3) D4 ordered spectral gating
on the adaptive substrate; (4) D3 permanentized fatigue as the §5.39
missing-ingredient candidate for competitive engines.
