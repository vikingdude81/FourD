# D8–D9 review packet: the relational-substrate test, run and scored

Self-contained packet for external review (2026-12-05). Companion to
`D_SERIES_FINDINGS.md` (D0–D7, commit 340e4af, reviewed → §5.55).
All numbers below are copied from committed raw artifacts:
`outputs/d8_log.txt` + `outputs/d8_laplacian.json` (FourD 4703fd3),
`outputs/d9_log.txt` + `outputs/d9_history_certify.json` (FourD d502f18).
RESULTS §§5.56–5.57. Pre-registrations: D8 `043d091`, D9 `5964091`
(gates and verdict tables committed before scoring). x99 (X99-TF-Q,
E5-2686 v4, CPU torch 2.15.0) replications of BOTH runs are CONFIRMED:
D8 x99 -> identical verdict D8_NULL-INTERVENTION, P1 0/3, dW
0.0488-0.0489 vs local 0.0494-0.0499 (max dev 0.0011); D9 x99 ->
identical verdict D9_NULL, P1 3/3, dW 0.1259-0.1262 vs local
0.1267-0.1271, all bearer hammings 0.0000 identical, cross-fits dev
0.0004; seed-noise controls somewhat higher on x99 (0.009-0.011), within
the pre-registered ±0.02 tolerance; carrier/noise ratio still ~13x.

## What §5.55 (your prior review) asked for

Your packet review identified that D7's steering readout collapsed W to
row sums (`nrm = Wmat.sum(1)`) — a diagonal degree interface — and
proposed the decisive follow-up: a substrate where full connectivity
enters state evolution, `ẋ = −L(W_t)x + F(x, b)`, `L = diag(W1) − W`,
plus (as the real decisive test) "a task whose solution depends on those
particular connections." D8 executed the interface half. D9 completed it.
The task half is NOT yet built — see Open questions.

## D8 — full-Laplacian interface (pre-reg 043d091)

Same D7 apparatus (fixed 600-cell 19-node geometry, 4-NN chord graph,
permanent Hebbian edge memory, bearer rule BETA=0.9 THETA=7 EPS=0.15,
bodies 9401–9403, engine seed 9201, probe seed 9202). Online steering
now feeds prefs through the full matrix:
`Pt = rownorm(P0 − LAM · Lhat(W_t) @ P0)`, `Lhat = L/max(deg)`, LAM=0.5.
(Interface fact recorded in pre-reg: `u_t` is 128-SUBJECT indexed; the
19-node prefs matrix is the only matrix-wise interface W can act on;
D7's row-sum readout is its diagonal special case.)
New control S1: degree-preserving rewiring `W'_B` (weighted 2-swaps,
row sums exact to 1e-10), used in cross-evaluation probes.

Result: G0 liveliness PASS (0.1122/0.1120/0.1121). Carrier P1 FAILED at
the absolute gate by ~1%: dW(A,B) = 0.0494/0.0497/0.0499 vs 0.05, while
seed-noise control collapsed 4× harder (0.0053/0.0050/0.0047; D7's was
0.021–0.024). Pre-registered verdict: **D8_NULL-INTERVENTION** — carrier
not certified, no bearer verdict issued.

Mechanism found in the near-miss: Laplacian coupling acts as a
**consensus synchronizer** — it compresses both history-separation and
seed-noise in the activity that writes W, and noise harder than signal
(ratio improved ~4× to ~10×, absolute level dropped under gate).

## D9 — carrier certification attempt (pre-reg 5964091)

Exactly two deltas, both implied by the synchronizer mechanism, nothing
else touched, gates byte-identical. Pre-committed closure clause: if P1
fails again, the full-coupling interface route closes, no tuning retries.
(1) lesion 35% eff-flip on [400,1900); (2) LAM 0.5 → 0.35.

Result: G0 PASS (0.0770/0.0768/0.0768). **Carrier CERTIFIED 3/3**:
dW = 0.1267/0.1269/0.1271 — 2.5× the gate, 24–27× seed-noise
(0.0053/0.0047/0.0048) — the strongest carrier signal in the D series.
Bearer gates then SCORED, first time at the full-matrix interface:
- ham(c_A,c_B) = ham(c_A,c_C) = ham(c_A,c_A;loop-off) = 0.0000, all bodies;
- all cross-fits identical at 0.8524 including fit(c_A; W_B) and
  fit(c_A; W_C); fit(c_A; W'_B) = 0.8513, g_rew 0.0011 vs gate 0.02;
- S1 rewiring control live on W (dW_rew 0.1814–0.1824);
- diagonal diagnostic reproduces D7 (0.7844–0.7847).

Verdict: **D9_NULL — bearer-inertness is interface-robust.**

## What this settles

D7's null was not an artifact of the degree readout. With full L(W)
coupling and a 25× noise margin, the substrate is changed by its
history (carrier certified), retains it (edge memory grows apart under
lesion, survives), and acts through it (loop steers prefs; fit improves
0.78→0.85 vs diagonal form) — and the enacted bearer record still does
not individuate. Your closing claim, realized with a certified carrier:
*"changed by its history, retaining it, even acting through it, without
those particular historical changes being necessary to its identity."*

Taxonomy state: body identity POSITIVE (D1); historical storage POSITIVE
(D6a/D7/D9); relational identity NEGATIVE at both tested interface
classes (degree readout D7; full-matrix coupling D9). Scope condition we
keep explicit on every bearer-side null: our competence measure is
fit-to-body-signs and the bearer rule converges c→s by design (§5.55 #4)
— the nulls are NOT a refutation of task-based relational identity.

## Open questions for review (the decisive experiment is NOT yet run)

1. The review's own decisive experiment — a TASK whose solution depends
   on the particular developed connections — requires a bearer competence
   measure not reducible to sign recovery. Is the right instrument a
   graph-native task on W itself (e.g., route/synthesis probes solvable
   only with the developed edge structure), or does the bearer have to be
   redefined so its attractor is not a fixed point of the rule?
2. Is there a competence measure under which the existing W_B vs W_C vs
   W'_B divergence (already certified large: dW 0.127, rewired 0.182)
   must imply functional individuation, without re-introducing the
   c→s washout? If yes, D10 pre-registers directly against the existing
   W records — no re-development needed.
3. Alternative reading to attack: at LAM=0.35 with prefs coupling only,
   does W ever re-enter the bearer's fitness pathway at all, or only the
   engine's? If the interface only changes engine transient dynamics and
   never the bearer functional, D9 may be testing bearer-inertness of a
   channel that is bearer-decoupled by construction. What design forces
   W through the bearer functional?
4. First-moment novelty-force decomposition for the Law of Absence
   (from the earlier audit) remains untested — still the recommended
   companion thread.

Reply with adopted/rejected scope corrections and a recommended D10
design constraint set; we will triage against artifacts as with §5.55.
