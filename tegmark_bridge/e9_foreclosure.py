"""E9 / Q6 — ADAPTIVE-FORECLOSURE FACTORIAL: structural vs developmental
identity in the FourD engine.
Pre-registered 2026-12-05 against the falsifiable prediction stated in
When_Identity_Is_Load_Bearing_v1_submission.pdf ("give the dynamical
system's bearer a task-driven objective that requires an integrated body
parameter, then repeat the self versus wrong-bearer test. The prediction
is that non-transferability then appears.").

DESIGN
  Body: dodeca19 substrate; BODY GAIN theta_b multiplies the engine's
    response: eng.steering_strength = 0.707 * theta_b. theta_b is hidden.
  Bearer record: scalar compensation gain c. Applied as
    eng.steering_strength = 0.707 * theta_b * c.
  Task (the objective the bearer must serve): MAINTAIN FORM — maximize the
    rotation-invariant mean resultant M of the agent population.
  Adaptation (developmental route): bearer hill-climbs c every ADAPT_EVERY
    steps: propose c' = c*exp(N(0, 0.2)), measure M over a 100-step probe,
    keep c' if improved. Bearer starts at c = 1.0 with NO knowledge of body.
  Transplant: bearer record c (frozen) moved between runs/bodies.
  Calibration: gain scan on dodeca19 fixes HOST band (M>0.85) and KILL band
    (M<0.3) BEFORE cells are scored (reuses Q8-style scan, run first).

CELLS (seeds x4 each)
  C1 open(theta_host) x frozen c=1          -> expect HOST (structural route open)
  C2 kill(theta_kill) x frozen c=1          -> expect DEAD (foreclosure works)
  C3 kill x adaptive bearer (from c=1)      -> expect RECOVERY (generic-policy escape)
  C4 kill(theta_A) x frozen bearer adapted on body theta_B  -> expect DEAD (wrong bearer)
  C5 kill(theta_A) x frozen bearer adapted on theta_A       -> expect HOST (own bearer)
  C6 open(theta_host) x frozen bearer adapted for theta_B  -> expect HOST
     (structural route dominates when open; B1-null consistency)

PRE-REGISTERED VERDICTS (fixed before scoring)
  DEV_IDENTITY_POSITIVE iff for all seeds:
      M(C5) - M(C4) >= 0.40,  M(C5) > 0.8,  M(C4) < 0.5
  ESCAPE_POSITIVE iff mean M(C3) > 0.7 (bearer can re-learn from zero)
  FORECLOSURE_VALID iff mean M(C2) < 0.3 and mean M(C1) > 0.8
  If FORECLOSURE_VALID fails, all other verdicts are VOID (calibration issue).
Falsifier for the Bearer prediction: C5 ≈ C4 (no bearer-specificity) or
C5 dead (implementation confound).
Run: python tegmark_bridge/e9_foreclosure.py
"""
import sys, os, json
import numpy as np
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine

phi = (1 + 5 ** 0.5) / 2
dodeca = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dodeca = np.c_[dodeca, np.zeros(20)]
dodeca /= np.linalg.norm(dodeca, axis=1)[:, None]
P19 = dodeca[:-1]
N, STEPS, FIRST = 128, 4000, 500
SEEDS = (9301, 9302, 9303, 9304)

def make(P, theta_b, c):
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    eng.steering_strength = 0.707 * theta_b * c
    return eng

def mstep(eng):
    eng.step()
    u = eng.u_t.cpu().numpy()
    return float(np.linalg.norm(u.mean(0)))

def run_fixed(theta_b, c, seed):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make(P19, theta_b, c)
    Ms = np.zeros(STEPS)
    for t in range(STEPS):
        Ms[t] = mstep(eng)
    return float(Ms[FIRST:].mean()), None

def run_adaptive(theta_b, seed, c0=1.0, adapt_every=100, probe=100, sd_prop=0.2):
    """Bearer hill-climbs c against measured M. Engine settings change
    mid-run via eng.steering_strength (the bearer acts through the gain)."""
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    rng = np.random.RandomState(seed)
    eng = make(P19, theta_b, c0)
    c = c0
    Ms = np.zeros(STEPS); ctrace = []
    for t in range(STEPS):
        Ms[t] = mstep(eng)
        if t < FIRST:
            cur = Ms[max(0, t-probe):t].mean() if t >= 10 else None
        if FIRST <= t < STEPS - probe and (t - FIRST) % adapt_every == 0:
            base = Ms[t-probe:t].mean()
            c_try = c * float(np.exp(rng.randn() * sd_prop))
            old = eng.steering_strength
            eng.steering_strength = 0.707 * theta_b * c_try
            trial = np.mean([mstep(eng) for _ in range(probe)])
            if trial > base:
                c = c_try
            else:
                eng.steering_strength = old
                for _ in range(0):
                    pass
            # note: trial steps already advanced the engine; continue
            Ms[t:t+probe] = np.nan  # exclude adapt probe window from stats
            ctrace.append((t, round(c, 4)))
    fin = Ms[FIRST:][~np.isnan(Ms[FIRST:])]
    return float(fin.mean()), dict(c_final=round(c, 4), ctrace=ctrace[-10:])

# ---------- calibration (must run before cells) ----------
calib = []
for g in (0.3, 0.5, 0.707, 1.0, 1.5, 2.0, 2.5, 3.0):
    Ms = [run_fixed(g, 1.0, sd)[0] for sd in (9301, 9302)]
    calib.append(dict(g=g, M=round(float(np.mean(Ms)), 4)))
    print("calib", calib[-1], flush=True)
host_cands = [c["g"] for c in calib if c["M"] > 0.85]
kill_cands = [c["g"] for c in calib if c["M"] < 0.3]
THETA_HOST = host_cands[0] if host_cands else 0.707
# kill band: pick the gain CLOSEST to theta_host that is dead (minimal foreclosure)
THETA_KILL = min(kill_cands, key=lambda g: abs(np.log(g / THETA_HOST))) if kill_cands else None
print(f"THETA_HOST={THETA_HOST} THETA_KILL={THETA_KILL}", flush=True)
if THETA_KILL is None:
    print("CALIBRATION FAILED: no kill band found; aborting cells")
    sys.exit(2)

res = {"calib": calib, "THETA_HOST": THETA_HOST, "THETA_KILL": THETA_KILL,
       "cells": {}}

def cell(name, fn):
    vals = []
    for sd in SEEDS:
        M, extra = fn(sd)
        vals.append(round(M, 4))
        print(name, sd, vals[-1], extra if extra else "", flush=True)
    res["cells"][name] = vals
    return vals

# C1 / C2
c1 = cell("C1_open_frozen", lambda sd: run_fixed(THETA_HOST, 1.0, sd))
c2 = cell("C2_kill_frozen",  lambda sd: run_fixed(THETA_KILL, 1.0, sd))
# C3 adaptive from zero
c3 = cell("C3_kill_adaptive", lambda sd: run_adaptive(THETA_KILL, sd))
# adapt bearers on bodies A and B (A = THETA_KILL, B = other kill gain)
theta_B = [g for g in kill_cands if g != THETA_KILL]
THETA_B = theta_B[0] if theta_B else THETA_KILL * 2.0
bA = []; bB = []
for sd in SEEDS:
    _, eA = run_adaptive(THETA_KILL, sd); bA.append(eA["c_final"])
    _, eB = run_adaptive(THETA_B, sd);    bB.append(eB["c_final"])
res["bearer_records"] = dict(A=bA, B=bB, THETA_A=THETA_KILL, THETA_B=THETA_B)
print("bearer A c:", bA, " bearer B c:", bB, flush=True)
# C4 wrong bearer (frozen c from body B) into body A
c4 = cell("C4_kill_wrongbearer",
          lambda sd: run_fixed(THETA_KILL, bB[SEEDS.index(sd)], sd))
# C5 own bearer (frozen c from body A) into body A, fresh run
c5 = cell("C5_kill_ownbearer",
          lambda sd: run_fixed(THETA_KILL, bA[SEEDS.index(sd)], sd))
# C6 open body x wrong-bearer c (structural route dominates?)
c6 = cell("C6_open_wrongbearer",
          lambda sd: run_fixed(THETA_HOST, bB[SEEDS.index(sd)], sd))

# ---------- verdicts ----------
m = lambda v: float(np.mean(v))
foreclosure_valid = m(c2) < 0.3 and m(c1) > 0.8
per_seed_dev = [c5[i] - c4[i] >= 0.40 and c5[i] > 0.8 and c4[i] < 0.5
                for i in range(len(SEEDS))]
verdicts = dict(
    FORECLOSURE_VALID=foreclosure_valid,
    ESCAPE_POSITIVE=m(c3) > 0.7,
    DEV_IDENTITY_POSITIVE=bool(foreclosure_valid and all(per_seed_dev)),
    per_seed_dev=per_seed_dev,
    means={k: round(m(v), 4) for k, v in res["cells"].items()})
res["verdicts"] = verdicts
print(json.dumps(verdicts, indent=1), flush=True)
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
                                 "e9_foreclosure.json"), "w"), indent=1)
print("WROTE e9_foreclosure.json")
