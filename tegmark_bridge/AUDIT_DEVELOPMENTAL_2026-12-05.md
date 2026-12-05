# Developmental-Architecture Audit — full FourD repository
(2026-12-05. Requested by user: audit entire repo for overlooked mechanisms of
structural plasticity, history incorporation, spectral selection, and
physical-bearer coupling; cross-reference against E8-E12. Question: does the
project already hold distributed components of a developmental architecture,
and could their integration demonstrate a system whose history becomes
physically incorporated into the very structure through which it continues to
exist and develop?)

Method: static audit of all root experiment scripts, `src/` packages,
`vfd_bridge/`, `tegmark_bridge/`, docs, README tables, and previously
unconsulted `outputs/` directories. All four parallel audit lanes were run
(delegation children died on a model-server context limit; lanes re-run
directly — no coverage lost). Findings below cite files verbatim.

## 1. The headline finding: TWO bearer formalisms exist, never joined

The repo contains two independent "bearer" implementations from different eras,
each supplying exactly what the other lacks:

### 1a. Root lane — enacted bearer state b_t (BearerEngine)
`bearer_state_competency.py`: `class BearerEngine(UniversalEngine)` reimplements
`step()` to close an incorporation loop:
```
influences_t = base_influences_t + bearer_weight * b_t        (perception biased by b_t)
activities_t = normalize(influences_t * fatigue_decay + noise) (decision)
b_{t+1}      = (1 - decay) * b_t + gain * activities_t + xi_t  (incorporation)
```
- **Enacted**: history (activities) is written into bearer state by the system's
  own dynamics; b_t feeds forward into the next step's perception. This is the
  loop E10-E12 never had (their record c is fitted by an external hill-climber —
  "counterfactual-probe incorporation," insertion M).
- Four competency metrics already implemented: `memory_horizon`,
  `lesion_recovery`, `adaptation_speed`, `self_maintenance`
  (immediate/cumulative-deficit decomposition).
- Related root machinery: `qrng_developmental_capture.py` — DC(Delta)
  persistence of a one-shot perturbation through the b_t loop;
  `perturbation_concentration_sweep.py` — found capture is driven by
  perturbation **shape/concentration (kappa)**, not entropy source.
  `fourd_self_vs_wrong_bearer.py`, `fourd_foreclosure.py`.

### 1b. Bridge lane — permanent bearer record c (E10c/E11/E12)
Per-agent record c_i over hidden body signs s_i, drive = c_i*s_i. The record is
**permanent** (no decay) and has the **right dimensionality** (one entry per
agent, matching the body), and E12 showed literal body knowledge is learnable
under orientation-defined payoff (`fit = M*max(gamma,0)`, accuracy 0.945-0.969,
DEV_IDENTITY3 POSITIVE). But c is never grown by the system itself.

### 1c. Why each lane stalled — visible only from the joint view
- Root b_t: dimension is n_sub = 8 (subsystem-level), decays (decay=0.04/step,
  ~25-step horizon), payoff is magnitude-only (gauge-blind).
- Bridge c: permanent and per-agent, but not enacted; and its engine's payoff
  defaults to magnitude-only (hence the E10c/E11 gauge).
- **The root Q6 foreclosure test was already run and is NULL, undocumented**:
  `outputs/foreclosure/result.json` — after foreclosing the structural route
  (pref-scale 0.15, bearer_weight 2.5, identity seeded into b_0 sustained only
  by the incorporation loop): `div_wrong ~ 0.0036 ± 0.0007` vs falsifier
  `div_fals ~ 0.0035` — no non-transferability. This result is NOT in
  RESULTS.md. Mechanistic reading from the code: an 8-dim decaying b_t cannot
  carry a 128-agent body identity; the foreclosure cell needed the c-channel's
  dimensionality and permanence, and the c-channel's foreclosure tests (E9/E10)
  never had the enactment loop. **The null and the positive are one experiment
  apart, and each is missing precisely the other's ingredients.**

## 2. History-incorporation mechanisms found (full inventory)

| mechanism | file | storage | feedback | permanence |
|---|---|---|---|---|
| agent x preference fatigue ("commitment fuel", D1b) | `universality_test.py` UniversalEngine(fatigue_type='gradual'), `tegmark_bridge/d1b_fatigue.py` | matrix (agent x pref) | gates rival removal / attention | NO — recovery term always on: `self.fatigue += fr*activities - rec*(1-activities)` (mechanism_extraction.py L133) |
| bearer state b_t | `bearer_state_competency.py` | vector (n_sub) | biases influences each step | NO — exponential decay |
| bearer record c | `tegmark_bridge/e10_body_signs.py`, `e11`, `e12` | vector (N agents) | effective drive c*s | YES — but only via external learner |
| subsystem fatigue (minimal models) | `mechanism_extraction.py`, `minimal_boundary_model.py` | vector | recovery/anti-lock | NO |
| permanence & hysteresis suite | `hysteresis_test.py` | (probe of the above) | fr_schedule histories (direct/ramp_up/ramp_down) | **KEY PARTIAL**: s3 shows *permanent lock-in* in the full engine; reduced skeletons show NO hysteresis — "whatever produces s3's permanent lock-in must live in something the reduced skeleton doesn't have: the bearer-state feedback loop" (docstring, L10-12) |
| deformation/hysteresis probes | `tegmark_bridge/b4_deformation.py`, `b4b_hysteresis.py`, `q7a_b4_invariants.py` | — | entity reconstitutes after deformation | NO hysteresis found (structural identity re-constitutes from configuration; §B4b) |
| recurrence quantification (RQA) | `src/recurrence/` (embedding, rqa, recurrence_plot) | observation only | none — measurement lane | n/a |

The recurring design pattern: **every history channel in the entire repo has a
recovery/decay term switched on.** No mechanism consolidates use into structure
(permanentization / plasticity gating) anywhere. The hysteresis suite located
genuine multistability in the full engine but it is lock-in of *state*, not of
*structure*.

## 3. Spectral selection lane

- `vfd_bridge/verify_vfd_spectrum.py`: 600-cell 1-skeleton Laplacian
  L = 12I - A has 9 eigenvalue families; designed-null filter
  H(lambda) = 7 - lambda/2 cancels the lambda=14 family (36/120 modes) exactly.
  Verified, read-only.
- `vfd_bridge/filter_ladder.py` (S1): cancellation efficiency scaling across
  600-cell -> lattices -> Barabasi-Albert; spectral granularity metrics
  (n_families, max_mult_frac, H_spec, adaptive_root). Read-only.
- `vfd_bridge/s2_substrate_control.py` (S2): polytope vertices as preference
  directions; contains the load-bearing confession (and RESULTS.md L291-296):
  **"topology enters only as the GEOMETRY of the 8 preference directions...
  There is no graph coupling in the dynamics"** and "'substrate' = preference
  geometry, not Laplacian-coupled node dynamics (that variant remains open and
  is the honest upgrade path)". The substrate's edges/spectrum have NEVER
  participated in any dynamics in this project.
- `tegmark_bridge/t1_sas_census.py` / `t2_mechanism.py`: boundary-negotiation
  signal dies under CENTRAL SYMMETRY (force field cancels exactly). Same
  symmetry E11 attacked by chirality — spectral and dynamical lanes meet here.
- `tegmark_bridge/t7_evolve_hostability.py`: selection pressure over substrate
  space itself (point-cloud individuals; mutations: jitter/add/delete/antipode
  "closure mutation"; fitness = boundary-negotiation z + boiling penalty).
  Substrate change exists — but only generational (external selection), never
  within-lifetime plasticity. Closure mutation never selected.

## 4. Physical-bearer coupling inventory

- bearer <- substrate: always (preference forces from P).
- bearer -> substrate: never within a lifetime. Only via t7 generations.
- bearer <-> engine-state: yes in root BearerEngine (b_t loop) — the only
  closed loop in the repo; and only there does permanent lock-in appear.
- bearer record -> dynamics: yes in E10-E12 but the record is written offline.
- Claimed-but-unwired in README/docs: Laplacian-coupled node dynamics variant
  (explicitly "open"); hyperspherical-harmonic instruments (proposed §5.35,
  untested); `positive_geometry_readout.py` is honest that it is spanning-tree
  polytope combinatorics, not positive-Grassmannian machinery.

## 5. Cross-reference: what E8-E12 assumed vs what this audit found

| E8-E12 assumption | repo mechanism that violates it |
|---|---|
| substrate frozen (P fixed, edges unused) | t7 evolves P by selection; S2/S1 spectral machinery ready to couple edges; RESULTS itself flags Laplacian-coupled dynamics as the open upgrade path |
| record c static during run (learned outside) | root BearerEngine grows bearer state during run from activity history |
| identity gate scored by magnitude payoff (gauge) | E12 fixed this for records; never applied to the enacted loop |
| "body" = fixed hidden signs | `fourd_foreclosure.py` already forecloses the fixed-preference route (and its null is sitting in outputs/, unlogged) |
| Law-of-absence needs fatigue (agent x pref memory) | the fatigue matrix exists and is 'commitment fuel' (D1b) but always recovers — never consolidates |

## 6. Verdict on the user's hypothesis

YES — the components of a developmental architecture are present and
distributed: (i) an enacted incorporation loop with competency metrics,
(bearer_state_competency + hysteresis + developmental-capture suite),
(ii) a permanent per-agent record channel with proven body-specificity and a
gauge-free payoff design (E10c/E12), (iii) a substrate-selection lane (t7) and
spectral machinery (S1/S2/VFD) that could make the substrate structurally
coupled, (iv) fatigue as commitment fuel. What is missing is not components but
three specific welds:

1. **Dimension + permanence weld**: move the enacted loop (b_t style) into the
   c-channel (per-agent x preference), i.e. grow the record from the agent's
   own exposure history inside the E10/E12 harness instead of hill-climbing it.
   Prediction from this audit: root foreclosure failed because b_t was 8-dim
   and decaying; the welded version is the cell the Aug-2026 paper specified
   (foreclosed x adaptive-bearer) at its correct dimension.
2. **Permanentization weld**: a use-dependent consolidation rule with a
   threshold (decay -> 0 above threshold; eligibility trace from activities).
   Without this, no history in this repo ever becomes structure. With it, the
   hysteresis suite's finding (lock-in lives in the bearer feedback loop)
   becomes an engineering handle rather than an accident.
3. **Orientation payoff weld**: E12's `fit = M*max(gamma,0)` gate applied to
   the enacted plasticity (growth of c / substrate plasticity gated by
   orientation-defined payoff), else the grown history inherits the gauge.

Candidate integration experiments (pre-register before running):
- **D1 enacted developmental identity**: E10c/E12 harness + enacted record
  growth (self-organized c from activity history + eligibility + consolidation
  threshold) + orientation payoff. Gates: enacted record discovers body signs
  (acc > 0.7, no external learner); DEV_IDENTITY3-grade competence from the
  grown record; wrong-history control; magnitude-payoff control must
  re-produce the gauge pair. Success = literal body knowledge *grown by the
  system from its own history* — the Aug paper's Q6 cell, finally at the right
  dimension.
- **D2 developmental substrate**: within-lifetime substrate plasticity on the
  preference/vertex channel (occupancy-weighted, permanentization threshold,
  orientation-gated), i.e. history incorporated on the substrate side; test
  whether form hostability then depends on the substrate's own history
  (construction-order/provenance dependence is already demonstrated in the
  LGI lane's fingerprint results, 15/15 — external support that history-in-
  structure is detectable in this stack).
- **D3 substrate-fatigue + Law interaction**: permanentized agent x preference
  fatigue (recovery off above threshold) — tests the §5.39 missing-ingredient
  hypothesis (fatigue/memory-based rival removal) against the gap-blindness
  result.

Scope discipline: the root foreclosure null (outputs/foreclosure/) must be
logged in RESULTS as §5.43 before any D-series is run, so the D-series
pre-registration honestly cites a prior null at the same question.

## 7. Addendum — external audit cross-reference (ChatGPT share 6b13a010, 2026-12-04)

The user shared an external retrospective review (ChatGPT, working from repo
state at commit 4fa61b5 — before this internal audit was pushed). Its claims
were triaged against ground truth per standing audit policy:

CONFIRMED (verified in outputs/ this turn):
- Path dependence at identical FINAL fatigue_rate=0.30: clarity_at_lesion
  ANOVA F=1795, p=1.9e-29; means ramp_up 0.109 | direct 0.241 | ramp_down
  0.296 (`outputs/hysteresis_test/path_dependence_summary.csv`).
- 70% of lesion runs never recovered within the window
  (`frac_never_recovered: 0.7`, 6000 steps, lesion at t=3000, fr=0.217).
- Additional ground-truth detail ChatGPT did not note: t_recovery ANOVA is
  NaN — recovery *time* was never measurable in that suite; "transient vs
  persistent" must be re-established with proper instruments, not assumed.
- b_t loop, 600-cell Laplacian 9 families / 36-mode filter cancellation,
  ordered-architecture inventory: match this audit's findings (independent
  confirmation).

GENUINELY NEW (adopted into the queue):
- **Transplant battery for the D2 substrate lane** — five cells that locate
  where developmental information resides:
  T1 reset bearer / keep developed substrate ("is history in the substrate?"),
  T2 reset substrate / keep bearer ("can bearer carry it alone?"),
  T3 exchange bearers between developed bodies, T4 exchange developed
  substrates ("does identity travel with organization?"),
  T5 exchange both ("is identity the RELATIONSHIP?").
  T5 is the relationship-carrier test — none of my original D-cells covered it.
- **Ordered spectral gating (D4)**: apply the same spectral constraint
  (VFD filter H(lambda)=7-lambda/2 style) in different TEMPORAL ORDERS to
  test whether development becomes history-dependent. ChatGPT's own caveat is
  load-bearing and correct: fixed linear filters of the same Laplacian
  COMMUTE, so order dependence can only emerge through interaction with
  evolving dynamics / nonlinearity / adaptive substrate — i.e., D4 is only
  well-posed on top of D2. Fold D4 into D2 as its order-sensitivity probe.
- **Taxonomy adopted**: structural development / developmental individuation /
  constitutive development (acquired organization changes what future events
  ARE for the system). Maps: D2 = structural, D1 = individuation, D1+D2
  coupled = constitutive.
- **Retrospective re-analysis lane (D0, zero new simulations)**: re-examine
  the hysteresis/criticality lesion data with E12-grade instruments to split
  "persistent deficit" into genuine developmental change vs geometric
  trapping vs original measurement limitation.
- **Physical-substrate extension (§7 of the review)**: implementing
  developmental plasticity in a real adaptive circuit/oscillator network.
  Note for feasibility: this stack already has the hardware lanes
  (breadboard-sim evolved champions + KiCad bridge, xiao ESP32 lab) — a
  use-dependent consolidation element in an evolved circuit is buildable
  here; long-term, post-D-series.

Corrected D-series queue: D0 (re-analysis) -> D1 (enacted record) ->
D2 (developing substrate) -> D2-T (transplant battery incl. relationship
carrier cell) -> D4 (ordered spectral gating on the adaptive substrate).
