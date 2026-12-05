"""PRIORITY-2 next / Foreign COMPETITIVE-SELECTION engine vs the Law.

5.31 scoped the Law of Absence: alignment-coupling engines (Kuramoto/
Vicsek) are gap-blind -- M(full600) = M(del1_s3) identically at every K.
Mechanistic hypothesis from that audit: absence becomes causally
load-bearing when the dynamics perform COMPETITIVE SELECTION (rival
removal) for preference basins.

This file implements a FOREIGN competitive engine with no FourD code
reuse in the dynamics, on the same apparatus (N=128 on S^3, 24-cone
grid, M/share/ent, noise floor 0.088, seeds 9201-9203, 3000 steps).

Engine C (capacity-limited softmax attractor -- winner-take-all for
basins):
  each step, agents rank by attraction (dot) to each preference vertex;
  only the top q fraction of a basin's claimants are actually pulled to
  that vertex; the rest fall to their NEXT-BEST vertex (displaced rivals
  re-compete there). q = basin capacity fraction. q=1 -> no competition
  (pure nearest-vertex pull). q scanned {1.0, 0.6, 0.35, 0.15}.
  u_i <- normalize(u_i + DT*(GAMMA*pull(u_i, assigned_i) + noise))
  DT=0.05 GAMMA=0.35 SIG=0.15, noise scaled by DT (5.31 fix).

Substrates: full600, del1_s3 (E8 seed-103), NOPREF (P=None: gate only).

PRE-REGISTERED (fixed before running; identical logic to 5.31):
  BOUNDARY GATE per q: NOPREF M > 0.7 -> cell DELIMITED.
  LAW TEST: LAW_COPIED iff M(full) < 0.30 AND M(del1_s3) > 0.70.
  OVERALL: if any q gives LAW_COPIED -> mechanism hypothesis SUPPORTED
  (absence hostability extends to foreign competitive-selection class).
  If all q LAW_NOT_COPIED -> hypothesis FALSIFIED for this engine;
  Law's domain stays FourD-implementation-specific pending more engines.
"""
import sys, os, json
import numpy as np
ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
from universality_test import make_macro_centers
from graphs import six00_cell

N, STEPS, FIRST = 128, 3000, 500
DT, GAMMA, SIG = 0.05, 0.35, 0.15
SEEDS = (9201, 9202, 9203)

_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64); V600 /= np.linalg.norm(V600, axis=1)[:, None]
d3 = int(np.random.RandomState(103).randint(120))
mask = np.ones(120, bool); mask[d3] = False
P_of = {"full": V600, "del1_s3": V600[mask], "nopref": None}

MC = make_macro_centers("s3", 24, "cpu").numpy().astype(np.float64)
MC = MC / np.linalg.norm(MC, axis=1)[:, None]

def tangent_noise(U, sig, rng):
    z = rng.normal(size=U.shape)
    z -= (z * U).sum(1, keepdims=True) * U
    return sig * z

def assign_competitive(U, P, q):
    """Capacity-limited basin assignment: rank claimants per vertex, top
    q*claim keep their vertex, losers get next-best vertex (one round)."""
    S = U @ P.T                      # (N, nP) attractions
    order = np.argsort(-S, axis=1)   # per agent, vertices best-first
    first = order[:, 0]
    # per-vertex claimants ranked by attraction
    assigned = first.copy()
    for v in np.unique(first):
        claim = np.where(first == v)[0]
        if len(claim) <= 1:
            continue
        cap = max(1, int(np.ceil(q * len(claim))))
        cl = claim[np.argsort(-S[claim, v])]
        losers = cl[cap:]
        # displaced rivals go to their next-best vertex
        nxt = order[losers, 1]
        assigned[losers] = nxt
    return assigned

def run_engine(P, q, seed):
    rng = np.random.RandomState(seed)
    U = rng.normal(size=(N, 4)); U /= np.linalg.norm(U, axis=1)[:, None]
    Ms, occ = [], []
    for t in range(1, STEPS + 1):
        drive = np.zeros_like(U)
        if P is not None:
            a = assign_competitive(U, P, q)
            V = P[a]
            drive = GAMMA * (V - (V * U).sum(1, keepdims=True) * U)
        U = U + DT * (drive + tangent_noise(U, SIG, rng))
        U /= np.linalg.norm(U, axis=1)[:, None]
        if t >= FIRST:
            Ms.append(np.linalg.norm(U.mean(0)))
            occ.append(np.bincount(np.argmax(U @ MC.T, axis=1), minlength=24) / N)
    p = np.mean(occ, 0)
    return (float(np.mean(Ms)), float(p.max()),
            float(-(p[p > 0] * np.log(p[p > 0])).sum()))

res = {}
for q in (1.0, 0.6, 0.35, 0.15):
    for name in ("full", "del1_s3", "nopref"):
        rows = [run_engine(P_of[name], q, s) for s in SEEDS]
        res[f"C_q{q}_{name}"] = {"M": float(np.mean([r[0] for r in rows])),
                                 "share": float(np.mean([r[1] for r in rows])),
                                 "ent": float(np.mean([r[2] for r in rows]))}
        r = res[f"C_q{q}_{name}"]
        print(f"q={q} {name}: M={r['M']:.3f} share={r['share']:.3f} ent={r['ent']:.2f}", flush=True)

verdicts = {}
for q in (1.0, 0.6, 0.35, 0.15):
    k = f"q{q}"
    if res[f"C_{k}_nopref"]["M"] > 0.7:
        verdicts[k] = "DELIMITED"
    elif res[f"C_{k}_full"]["M"] < 0.30 and res[f"C_{k}_del1_s3"]["M"] > 0.70:
        verdicts[k] = "LAW_COPIED"
    else:
        verdicts[k] = "LAW_NOT_COPIED"
print("VERDICTS:", json.dumps(verdicts))
json.dump({"results": res, "verdicts": verdicts},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "competitive_engine.json"), "w"), indent=1)
