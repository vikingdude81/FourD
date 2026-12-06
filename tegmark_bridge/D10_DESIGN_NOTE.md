# D10 design note — cross-repository precedents for the decisive competency test

Status: DESIGN NOTE, not a pre-registration. Read-only cross-repo audit
performed 2026-12-05 after the external reviewer's repository scan
(shared transcript archived in the vault). Every precedent number below
was grep-verified against committed files in the named repo the same
day; claims that failed verification are marked.

## Why D10 exists

D9 (§5.57, replicated on x99: dW 0.126-0.127, P1 3/3 both machines,
bearer hammings 0.0000 identical) closed the interface route: no
connectivity-to-state coupling we tested makes the bearer record
individuate. The open question is the reviewer's "decisive experiment":
is there a TASK whose solution requires the particular developed
connectivity — competency that is relational, not record-shaped.

## Verified precedents (Harmonic Field Consciousness repo)

P1. Constitutive GPT obligate-task calibration —
`paper/constitutive_gpt_addendum.md`, `paper/bearer_theory_empirical_consolidation.md`
(Aug 2026). VERIFIED numbers: hidden-arm identification task, chance
0.125, context-only learner 0.170, full-history learner 0.874,
incorporated model 0.858 (0.732 at horizon 2000); ablation gate:
freezing the write collapses accuracy. Self-vs-wrong-bearer: own stream
0.633 falling to 0.118 (chance) at lambda=1 swap; INDEPENDENT stream
carrying the same private code holds 0.605 — separating
body-specific-information dependence from one-random-realization
dependence. This is the escape-foreclosure logic D10 needs, already
debugged once.

P2. G7 frozen bearer — `paper/g3_g7_findings.md` (Sep 2026). VERIFIED:
bearer policy bit-frozen (internal change 0.000) while competency vs a
moving world went +0.439 (D=0) -> -0.229 liability trough (D~60-105) ->
+0.4404 at D=600 (100.2% recovery at world-period multiples). Lesson for
D10: relational competency can be measurable WITHOUT the internal record
differing — frozen-evaluation designs can detect bearer-substrate fit
that record comparisons miss. (The doc's own "liability bridge to L5"
was later withdrawn; see P3 correction.)

P3. L5 construction-order experiments —
`paper/l5_memory_construction_order_report.md`,
`paper/l5_friction_flow_construction_order.md` (Oct 2026; corrected
2026-11-11 per AUDIT_NOV2026.md §A). The four-condition design is the
transferable instrument: memory channel ABSENT / ATTACHED-AFTER
(retrofit) / ATTACHED-THEN-ADAPTED / PRESENT-THROUGHOUT (grown-in),
identical everything else. VERIFIED corrected state: grown-in record is
DEPENDS_ON_RECORD (real-token erasure Delta-NLL +0.052 [+0.032,+0.092],
load-bearing 15/15 seeds); retrofit record available but idle (+0.0006);
xi-friction flow profiles separate grown-in from retrofit with
opposite-sign structure (M3 L0 anti-damping deeper, L3 braking
stronger; signs hold every seed).
CORRECTIONS to the reviewer's summary (it read struck-through text):
"erasing the record improved performance" and "grown-in tax /
RECORD_IS_TAX" are WITHDRAWN, and the "single-seed" caveat is
superseded by 15-seed replication. Absorb the design, not the dead
framing.

P4. HFC machinery inventory — VERIFIED present: `experiments/
category1_network_topology` (small-world/scale-free/lattice/modular +
hub removal by degree/betweenness/eigenvector with random controls),
`category2_dynamics` (perturbation recovery, mode coupling,
criticality), `category9_memcomputing` (SPECIFICATIONS ONLY — no
completed memory-encoding implementation; do not cite as results).

## Other repos

- consciousness-emergence-testbed: architecture specifies
  predictive-error updates + integration + causal monitoring; lesion and
  novelty-adaptation experiment plans exist; several documented
  algorithms are placeholders. Use as measurement vocabulary only.
- helios-trajectory-analysis: `helios/analysis/temporal_causality.py`
  transfer-entropy style estimator exists but is a naive conditional
  histogram estimator (no proper conditioning on target past). NOT
  evidence-grade; would need rewrite + surrogate validation before any
  W_t->b_{t+1} vs b_t->W_{t+1} claim. Deprioritized: controlled
  interventions + transplants remain our causal instruments.

## D10 design constraints (for later pre-registration)

1. Graph-native obligate task ON the developed W: the payoff channel
   must be a function of the particular developed edge structure (e.g.
   a hidden code whose instances are read out only through W's
   connectivity — path/route or synthesis probes), with escape routes
   foreclosed BEFORE bearer training (P1 logic: a context-only learner
   must provably fail; report its accuracy against chance).
2. Control set (all required): matched bearer-substrate pairs; CROSSed
   pairs (bearer of B on substrate of C and vice versa); independent
   same-task learner with the same code (P1's 0.605 control);
   degree-preserving rewired substrate (D8/D9 S1, degrees fixed to
   1e-10 — if competency survives rewiring, effect is degree-mediated,
   not relational); frozen evaluation (P2: bearer policy frozen, task
   world varied) as a second readout.
3. Construction-order arm (P3): substrate attached throughout
   development vs attached-after-development vs absent — construction
   order as the independent variable for relational competency. This
   converts the L5 2x2 into FourD's bearer x substrate matrix.
4. Gates to pre-register (draft): liveliness of task channel;
   obligate-foreclosure proof (context-only ~ chance, full-history >>
   chance); relational POSITIVE iff own-pair competency > crossed-pair
   by margin AND survives neither rewiring nor independent-learner
   explanation; noise controls as in D7-D9 (2x seed-noise rule).
5. Scope discipline: one experiment; does not reopen D0-D9; does not
   re-merge the consciousness repos' scope into FourD — mechanisms and
   controls only, FourD remains the platform. Pre-registration separate
   from any exploratory calibration run.

## What was NOT absorbed

- "Record-is-tax / erasure improves performance" (withdrawn 2026-11-11).
- Memcomputing "results" (specs only).
- HELIOS transfer entropy as evidence (implementation inadequate).
- Reviewer's G7/L5 chart values were approximations; canonical numbers
  are the ones above from committed files.

## Consolidated-review round (2026-12-05, share t_6b14744be28…, 20,201 chars)

Reviewer produced a combined D8–D9 + repo-scan summary. Its D8–D9
numbers match our committed artifacts exactly (dW 0.1267–0.1271,
controls 0.0047–0.0053, 24–27x, cross-fit 0.8524, g_rew 0.0011).
Reviewer noted x99 replication pending at retrieval; CONFIRMED as of
FourD 5525f30. Newly adopted constraints:

C1. Interface scale invariance. D8/D9 normalize `Lhat = L/max(deg)`,
    so `Lhat(aW) ~= Lhat(W)` for any a>0: the ACCUMULATED AMOUNT of
    historical weight is quotiented out by the interface. D10 must
    either use a scale-aware readout (unnormalized L, or fixed
    reference scale) or explicitly state the equivalence class it
    tests. Three-level taxonomy adopted: stored information (full W_t
    history) / accessible information (what the interface transmits) /
    constitutive information (what competency requires).

C2. Graph-native state evolution as the candidate substrate loop:
    `x_{t+1} = x_t - eta*L(W_t)*x_t + B*a_t` — bearer-selected actions
    drive an independently evolving network state (signal
    transmission / synthesis / control through the developed network),
    replacing preference-only steering.

C3. Artifact requirement: D9 JSON holds summary metrics only, no full
    W matrices. D10 runs must archive W_t, bearer records, initial
    conditions, seeds and trajectories; D9 substrates cannot be reused
    for transplants.

C4. THIRD recurrence of the withdrawn L5 sign, rejected again with
    receipts: consolidated review §4.3 cites record-erasure ΔNLL
    −0.26375, "causally active but costly", "grown-in worse overall".
    All three are struck-through padding artifacts per the
    CORRECTION 2026-11-11 header of
    `l5_memory_construction_order_report.md`: pad = id 0 scored on
    15.4% of targets. Real tokens: M3 grown-in ΔNLL **+0.037**
    canonical, **+0.052 [+0.032, +0.092] over 15 seeds, 15/15
    DEPENDS_ON_RECORD** — erasure HURTS; the grown-in record is
    load-bearing. Corrected sign STRENGTHENS the P3 construction-order
    precedent. The L5 friction profile (M3 L0 −1.48, L3 +0.96) stands:
    independent instrument, pad-free, re-verified this round.

Re-verified this round: G7 K2 record-wipe identity control (518 cells,
max |advantage| = 0.0); G7 day trajectory +0.439 → −0.229 (D≈60–105)
→ +0.4368/+0.4382/+0.4404 at 200/400/600; Constitutive GPT
write-freeze ablation-to-chance gate.

Reviewer's proposed D10 protocol (gate-zero foreclosure before bearer
training; own/crossed bearer×substrate transplant matrix with frozen
learning at evaluation; untrained-bearer baseline; construction-order
extension kept separate) is consistent with items 1–5 above and is
adopted as the pre-registration skeleton.

---

## PRE-REGISTRATION — D10 (locked 2026-12-05, before scored run)

Module: `tegmark_bridge/d10_relational_task.py`. Smoke runs used reduced
scales (DEV<=1200, EPISODES<=120, EVAL_EP<=5) and were NEVER scored.
Scored run uses registered defaults: DEV=2000, EP=100, EPISODES=300,
EVAL_EP=10, SEEDS=[9801,9802,9803,9804,9805] (locked; no seed changes
after calibration). Cull rule (pre-task, structural): a pair is dropped
iff goal node has <2 W0-support edges at density threshold 0.01.

Design (as calibrated, locked):
- C1: raw L(W), single fixed ETA = 1/max weighted-degree(W0) per pair.
- C2: x_{t+1} = 0.80*(x_t - ETA*L(W_t)x_t) + e_a; clip +-5.
- Development: shared drives, Hebbian BETA_H=2e-4, leak DECAY_W=5e-4,
  clip W<=4. Body B gets ONE critical-period goal-region lesion at
  t=0.4*DEV: every support edge of target and its 1-hop ring rescaled
  by U[0.3, 3.0]. Body C = clean control with independent drives.
- Task: stationary signal injection, target injection forbidden;
  reward = energy at target. Learner class locked: softmax bandit over
  stationary single-injection actions, outcome access only (never W),
  lr=0.2, frozen at evaluation. Informed = full-W greedy (horizon 3),
  generic = fixed/round-robin/greedy-without-lookahead baselines.
- Decisive: frozen own-pair vs crossed-pair competency matrix;
  degree-preserving rewire control; independent same-substrate learner
  replication; untrained baseline.

Locked thresholds:
- Carrier: dW>=0.05 AND dW>=2.0*dW_ctrl AND min liveliness>0.05 (all pairs).
- Z1: mean informed competency >= 0.12. Z1b: mean generic <= 0.55*informed.
- Z2: mean informed-action-distribution TV across pair >= 0.15.
- Pair eligibility for R1: min(informed)>=0.10 AND tv>=0.15; >=2 eligible required.
- R1: mean(own)-mean(crossed) >= 0.08 AND per-pair own-sum > crossed-sum.
- Rewire: survive iff C(rewired) >= 0.80*C(own).
- Indep replication: |indep_own - own| <= 0.10 per eligible pair.
- own_beats_untr: mean own > mean untrained + 0.02.

Verdict ladder (locked): CARRIER_FAIL -> TASK_NOT_OBLIGATE ->
NULL_RELATIONAL -> REL_POSITIVE_DEGREE_MEDIATED (if rewire survives) ->
REL_POSITIVE_NO_REPLICATION -> RELATIONAL_POSITIVE.

Predictions (pre-registered, not gates):
P1 bearer competence is substrate-specific: own > crossed (R1).
P2 degree-preserving rewiring collapses competence (rewire_survive false)
   -> connectivity, not degree statistics, is the bearer's world.
P3 policies trained on different bodies differ measurably
   (policy_rel_dist mean > 0.2) -- unlike D9's all-zero bearer deltas.


PRE-REGISTRATION — D10b (locked 2026-12-05, before scored run)
Fork of D10 with exactly three registered deltas (module
d10b_relational_task.py), each mandated by the §5.59 retrospective
oracle diagnosis. Smoke calibration at reduced scales (D10B_DEV<=1200,
D10B_EPISODES<=120, D10B_EVAL_EP<=5) NEVER scored.

Scored defaults (locked): DEV=2000, EP=100, EPISODES=300, EVAL_EP=10,
seeds [9801..9810] (fixed candidate list, no post-hoc seed changes).
Geometry/development/lesion/task identical to D10 pre-reg (N=24,
W0_P=0.15, ETA=1/max-wdeg(W0), x_{t+1}=0.80*(x_t-ETA*L(W_t)x_t)+e_a
clip +/-5, BETA_H=2e-4, DECAY_W=5e-4, W<=4, critical-period ring
lesion U[0.3,3.0] at t=0.4*DEV, goal-support cull <2 @0.01).

B1 PRE-TASK ORACLE GATE (decisive instrument): before any bearer
training, enumerate all 23 permitted stationary injection actions on
each developed substrate by deterministic replay (identical instrument
to §5.59 retro; analytic form J_W(a)=e_r^T(I-A)^{-1}e_a verified equal).
Pair enters R1 iff (i) argmax action FLIPPED between bodies and
(ii) oracle_adv = [J_A(argmaxA)+J_B(argmaxB)-J_A(argmaxB)-J_B(argmaxA)]/2
>= GATE_ADV = 0.08. Requires n_gated >= 3 else verdict
D10B_INSUFFICIENT_GATED_PAIRS (honest recording, no seed shopping).

B2 LEARNERS: bias-only softmax REINFORCE as D10 (lr=0.2), plus
epsilon-greedy behaviour mixture eps=0.25 during training (escape of
§5.59 shared-action lock-in); THREE learners per body (learner seeds
seed+41..43 / seed+51..53) + one same-substrate independent control
learner on A (seed+61). Evaluation frozen greedy argmax(b), averaged
over the 3 learners per body.

B3 REWIRE: delta=min(w1,w2) two-swap (weighted degrees preserved
exactly, assert in code). Rewire ratio MATCHED: mean(body-A learner
score on rewired A) / mean(same body-A learner scores on own A).
REWIRED_SURVIVE threshold 0.80 (ratio >= 0.80 -> degree-mediated).

DECISIVE R1 (gated pairs only): mean(own) - mean(crossed) >=
R1_MARGIN = 0.08 AND every gated pair strictly own > crossed.
Support: own_beats_untr (own > untrained + 0.02); policy-distance
control pol_control_pass: policy_dist_cross (mean rel-dist over the 9
A-vs-B learner pairs) > policy_dist_same (3 same-body A pairs) per
gated pair; realization efficiency eff = margin/oracle_adv reported.
Carrier/Z1/Z1b/Z2 gates as D10 (task-obligate foreclosures on gated
set). Verdict ladder: CARRIER_FAIL / TASK_NOT_OBLIGATE /
INSUFFICIENT_GATED_PAIRS / NULL_RELATIONAL / REL_POSITIVE_DEGREE_
MEDIATED (if rewire survives) / RELATIONAL_POSITIVE.

Predictions: P1 (relational identity): gated pairs show certified
own>crossed and mean margin >= 0.08. P2 (attribution): matched rewire
ratio < 0.80 (competence is configuration-specific, not degree).
P3 (policy control): cross-body policy separation > same-substrate
learning-noise control. Artifacts: all W0/WA/WB and learner biases
archived (npz) per C3.

---
PRE-REGISTRATION - D10c rewire-carrier discriminator (locked 2026-12-05, before scored run)

ZERO re-development (C3-compliant): loads archived D10b artifacts only
(d10b_artifacts.npz WA/WB + frozen learner biases; d10b_relational.json
gate_pass pairs). ETA/TARGET re-derived exactly as D10b; evaluation is
deterministic greedy replay (identical to D10b evaluate; own-score
denominators reproduce D10b values). Gated pairs: the 5 from D10b
(9802, 9805, 9806, 9807, 9810). EVAL_EP = 10, EP = 100 (unchanged).

Three rewire arms per pair, matched own-score denominators, HOLD = 0.80:
  S delta-min degree-preserving swap (D10b arm, rng seed+81, body A only;
    reproduced as internal consistency check - must match d10b
    rew_ratio_match to 4 decimals; mismatch => run invalid).
  E EDGE-EXACT WEIGHT SCRAMBLE: pairwise weight swaps between existing
    edges (rng seed+91 body A, seed+92 body B); adjacency and global
    weight multiset held exactly (asserted); per-node weighted-degree
    placement scrambled (report deg_rel_E). Ratio_E = min(ratio_E_A,
    ratio_E_B) per pair.
  N NULL rewire: as many random delta-free 2-swaps with fresh weights
    U[wmin,wmax] as the edge count (rng seed+101, body A); breaks
    degrees, multiset, adjacency (instrument floor).

Descriptive (not decision): spectral rel-dist per arm (max eigenvalue
shift / max abs lambda).

VERDICT LADDER (registered, in order):
  mean ratio_N >= 0.80  -> D10C_INSTRUMENT_NULL (floor not sensitive)
  ratio_S >= 0.80 and ratio_E >= 0.80 -> D10C_ADJACENCY_INSENSITIVE_BOTH_HOLD
  ratio_S >= 0.80 and ratio_E < 0.80  -> D10C_DEGREE_PLACEMENT_CARRIER
    (competency rides weighted-degree PLACEMENT, not adjacency, not the
     weight pool)
  ratio_S < 0.80 -> D10C_S_ARM_REPRODUCED_AS_NULL (contradicts D10b;
    investigate before any claim)

D10C_LIMIT smoke mode never scored. No seed/pair selection changes.


---

PRE-REGISTRATION — D11 (locked 2026-12-05, before any scored run)

Question: does frozen learned competency PERSIST through deep substrate
turnover while the bearer keeps working — and is that persistence bound
to the degree-placement carrier identified by D10c?

Zero re-development: load archived D10b substrates (WA/WB) and frozen
learner biases from d10b_artifacts.npz only. Pairs: the five D10b gated
pairs 9802/9805/9806/9807/9810. Geometry, targets, eta, greedy evaluate,
own-score denominators identical to D10b/D10c. EVAL_EP=10, EP=100.

REGISTERED DESIGN HISTORY (all smoke-only, never scored):
 - v1 node-replacement turnover (replace each node's incident edges,
   preferring non-current partners) failed instrument checks: partner
   weight inflation broke weighted degrees (deg_rel ~0.6) and it
   collapsed competency faster than the scramble arm. Abandoned.
 - Sparsification (drop weights below global median, run turnover on the
   sparse substrate) was probed and REJECTED: competency of 9805
   collapses in the sparse regime (ratio 0.03 at light turnover). Abandoned.
 - Probe: the exact delta-min 2-swap walk saturates support turnover at
   0.04-0.16 on these dense developed substrates regardless of budget
   (few free non-adjacent slots survive exact degree preservation), and
   valid-swap density saturates near churn ~1.6 at 1536x attempt depth.
   D11 therefore measures depth as CHURN (valid swaps per support edge)
   on the FULL substrate, not support turnover, and gates it.

MECHANISM: repeated delta-min 2-swaps, verbatim D10b B3 / D10c S loop,
attempt budget 3*r*m0 at stages r = 1, 8, 64, 512 (m0 = initial support
size; r=1 = exactly the D10b budget 3*m0). Weighted-degree deviation
asserted < 1e-9 after every stage.

ARMS (body A primary; body B for X symmetry; rng seeds fixed):
  T-DEV  bearer at work: before each swap stage, development runs under
         the frozen policy mixture's greedy routine (DEV_T=5 episodes =
         500 steps per stage; total 2000 steps = D10b lifetime
         development): W += BETA_H*outer(x,x) - DECAY_W*W, clip [0,4].
         rng seed+111.
  T-NO   turnover only, no development. rng seed+81 (D10c S rng).
  T-X    matched-attempt-budget destroyer: same stage budgets, whole
         edge weights relocated to new non-adjacent partners WITHOUT
         degree compensation. rng seed+91 body A, seed+124 body B.
         Ratio_X = min over bodies.

LOCKED GATES (final stage r=512, means over the five gated pairs):
  R3a INSTRUMENT-DEPTH    mean churn(T-NO, r=512) >= 1.0
  R3b INSTRUMENT-REPRO    |ratio(T-NO, r=1) - stored d10b
                          rew_ratio_match| <= 0.001 for EVERY pair
  R1  PERSISTENCE         mean ratio(T-DEV, r=512) >= 0.80
  R2  CARRIER-DEPENDENCE  mean ratio(T-X,   r=512) <  0.80
HOLD = 0.80 (inherited).

VERDICT LADDER (registered, in order):
  not R3a or not R3b   -> D11_INSTRUMENT_NULL_TURNOVER
  R1 and R2            -> D11_PERSISTENCE_DEGREE_LOCKED
  not R1               -> D11_NULL_TURNOVER
  R1 and not R2        -> D11_TURNOVER_INSENSITIVE

Descriptive only: ratio and sup_turn trajectories over r, churn
trajectories, deg_rel per arm, spectral rel-dist (expected to
mis-rank damage per D10c). D11_LIMIT smoke mode never scored. No
seed/pair/threshold changes after scoring. x99 replication expected
byte-identical on pair|SUMMARY lines.
