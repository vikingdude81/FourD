# D-Series Findings: Where Does Developmental History Live?
Self-contained review packet — 2026-12-05. Covers §§5.44–5.54 (D0–D7).
Every number below is grep-verified against the committed artifact in
`tegmark_bridge/outputs/` named at the end of each section. Ledger:
RESULTS.md §§5.43–5.54; paper: PAPER_OBSERVERS_NET.md §5.5 + §6.

## Question
A "bearer" (the agent-side attractor that carries identity in this
program) develops on a "substrate" (the geometric engine side). Does
developmental HISTORY individuate the bearer, and can the SUBSTRATE
carry that history? The D-series runs pre-registered interventions
(lesions, gating, injection routes, edge-weight memory) and asks which
side the record survives on.

## Shared apparatus
600-cell P0 19-node substrate (fixed by construction in D6a/D7),
N=128 agents, bearer rule BETA=0.9 THETA=7 EPS=0.15 (D1-enacted form:
agent commitment flips drive the record c), bodies 9401–9403, engine
SEED 9201, probe seed 9202. Lesion arm B = flip 20% of effective signs
on steps [500,1500). Control C = same history, seed 9205 (seed-noise
floor). Every experiment: pre-registration committed before scoring;
intervention LIVELINESS instrumented in-run (a dead intervention is
reported NULL-intervention, not a scientific null); verdicts read from
run logs only; all ledger values grep-verified vs committed outputs;
dual-lane replication (local 5090 + x99).

## Verdict table (one line each)
- D0 (§5.44) audit baseline: harness anatomy; nothing scored. [d0 audit]
- D1 (§5.45) ENACTED_IDENTITY **POSITIVE 3/3**: the bearer record
  self-grows and CONSOLIDATES; wrong-body fitness ≤0.0018, gauge-mirror
  0.000, threshold-off tail churn 190/body vs 0 on. Identity =
  permanence, not acquisition. Numbers corrected by share audit
  (commit 57ff63d). [d1_enacted.json, d1b_log.txt]
- D2/D2b (§5.46) substrate injection NEGATIVE — RE-SCOPED by audit:
  apparatus reset engine fatigue every timestep (memoryless-engine
  regime). disp ≈ 0.01 << 0.05. [d2 artifacts]
- D3 (§5.48) permanent gain damage NULL — verified-active intervention.
- D4 (§5.47) gate-order NULL — RE-SCOPED by audit: gate was likely a
  NO-OP (converged drive eff=c·s=1 is a fixed point of every
  (Lc+I)^-1). [d4 artifacts]
- D5 (§5.49) missing-ingredient transfer to foreign competitive
  engines MECHANISM_NOT_CONFIRMED; all 10 arms LAW_NOT_COPIED;
  agent_perm ΔM ≤ +0.004 vs 0.70 gate. Competitive-engine line CLOSED.
  x99 bit-for-bit identical, all 30 cells. [d5_log.txt, d5_x99_log.txt]
- D4b (§5.50) gating moved to the substrate DRIFT field, liveliness
  measured live (0.268–0.312 vs 0.05 gate): still NULL — Δfit 0.0000,
  disp 0.0000. Mechanistic lesson: gating the bearer DRIVE is vacuous
  at ANY window (enacted bearer re-converges eff≡+1 in <20 steps).
  [d6_log.txt]
- D6c (§5.51) developing substrate ON the fatigue-bearing engine (D2's
  bug fixed): NULL, disp 0.0097–0.0098. Fatigue memory does not rescue
  substrate individuation. [d6_log.txt]
- D6b (§5.52) developmental degeneracy probe (response-to-novel-body):
  differences 0.012–0.013 clear seed-noise ~10x but fail the 0.05
  resolution gate. Degeneracy stands. [d6_log.txt]
- D6a (§5.53) EDGE-WEIGHT SUBSTRATE **POSITIVE — first substrate-side
  retention**: fixed geometry + permanent Hebbian co-activation on 45
  chord edges stores history: dW 0.0795–0.0830 vs same-history
  seed-noise 0.0199–0.0239 (3.3–4.0x, 3/3 bodies). BUT E2: post-hoc
  strength-weighted readout is bearer-inert (fit gap 0.0013–0.0018)
  and degrades fit 0.858→0.778. [d6_log.txt, d6_x99_log.txt
  byte-identical]
- D7 (§5.54) CLOSED LOOP — W_t steers prefs online (kappa=1) while
  development writes W_t: **NULL** for bearer individuation, but P1
  PASSED: steering AMPLIFIES memory separation (dW 0.0579–0.0602 vs
  0.0480–0.0482 steer-off, 3/3). Enacted-record Hamming = 0.0000
  across history, seeds, AND loop-on/off; fit gaps 0.0007–0.0009 at
  control floor. Loop liveliness 0.45. [d7_log.txt (D7_EXIT 0),
  d7_x99_log.txt, d7_w_substrate.json; x99 within ±0.02 tolerance,
  9402/9403 bit-identical]

## The double dissociation (headline)
1. BEARER side: the enacted record carries identity (D1 positive;
   survives wrong-body, mirror, threshold controls).
2. SUBSTRATE side: history CAN be stored durably — geometry no, edge
   weights yes (D6a), and closed-loop steering makes the storage
   strictly BETTER (D7 P1) — yet no substrate carrier, open- or
   closed-loop, individuates the bearer (D2b/D3/D4b/D6c/D6b/D7 all
   null with verified-live interventions).
   => "The bearer is not the thing changed" survives its strongest
   substrate-side construction. Storage-quality and bearer-
   individuation DISSOCIATE: the better the loop records, the more
   irrelevant the record is to which bearer develops.

## What closed / what is open
CLOSED: competitive-engine transfer (D5, last-variant discipline);
substrate-side individuation via all injection routes tested, after
audit-corrected re-tests (D4b/D6c/D6b/D7). OPEN / next candidate:
boundary conditions on bearer permanence itself — consolidation
lesions applied to the RECORD post-development (Θ-tests on D1), and
whether any readout form exists that makes the D6a edge record
bearer-relevant (only kappa=2 pref scaling tested, one form).

## Scope conditions (do not over-read)
- All results are in-engine analogues, not claims about brains or LLMs.
- "Fixed geometry" positives (D6a/D7) are in the permanent-accumulation
  (no-decay) regime; W is an occupancy-statistics record.
- Degeneracy verdict (D6b) is apparatus-bounded (0.05 resolution gate).
- Disclosure discipline: out-of-interface prediction ≠ out-of-library
  discovery ≠ out-of-library geometry recovery; state the mode.

## Review hooks for external critics
- §5.47 D4 no-op argument: Lc·1=0 => (Lc+I)^-1·1=1 (audit-adopted).
- §5.46 fatigue-reset scope (Dev.to_torch zeroes eng.fatigue at top of
  every timestep — verified code path).
- D7 ham(c_A,c_D)=0.0000: turning the whole memory loop on/off never
  moves the enacted record — strongest single number in the arc.
- D1 corrected margins: 57ff63d; original ledger had transcription
  errors caught by an external share audit (chats/2026-12-05_fourd-
  d-series-share-audit-chatgpt.md in the theology-philosophy vault).
