"""Competitive engine variant D / density-discounted attractor.

5.39 variant C (per-step capacity WTA) gave LAW_NOT_COPIED at all q, but
diagnostically produced NO order anywhere (M~0.07 below noise floor
0.088 at every q, M(full)=M(del1) identically). Mechanistic reading:
per-step displacement to next-best vertex maintains a symmetric
equilibrium; the FourD del1 effect is CUMULATIVE rival removal --
fatigue degrades crowded basins over time, cascading agents toward the
gap. Variant D implements that accumulation directly (no FourD code):

  rho_v: EMA occupancy of vertex v (rate 0.05).
  each agent pulled toward argmax_v [ u.p_v / (1 + BETA*rho_v) ]
  i.e. crowded basins discount; empty (gap) regions win by default.
  BETA scan {2, 10, 50} (BETA=0 is variant C q=1).

PRE-REGISTERED GATES IDENTICAL to 5.31/variant C (no gate movement):
  NOPREF M>0.7 -> DELIMITED; LAW_COPIED iff M(full)<0.30 and
  M(del1_s3)>0.70. Variant D is an engine-variant scope expansion,
  recorded as such; if also negative -> mechanism hypothesis remains
  unconfirmed for foreign engines, Law scope unchanged.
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

def run_engine(P, BETA, seed):
    rng = np.random.RandomState(seed)
    U = rng.normal(size=(N, 4)); U /= np.linalg.norm(U, axis=1)[:, None]
    Ms, occ = [], []
    if P is not None:
        rho = np.full(len(P), N / len(P))
    for t in range(1, STEPS + 1):
        drive = np.zeros_like(U)
        if P is not None:
            S = U @ P.T
            D = S / (1.0 + BETA * rho)
            a = D.argmax(1)
            V = P[a]
            drive = GAMMA * (V - (V * U).sum(1, keepdims=True) * U)
            cnt = np.bincount(a, minlength=len(P))
            rho = 0.95 * rho + 0.05 * cnt
        U = U + DT * (drive + tangent_noise(U, SIG, rng))
        U /= np.linalg.norm(U, axis=1)[:, None]
        if t >= FIRST:
            Ms.append(np.linalg.norm(U.mean(0)))
            occ.append(np.bincount(np.argmax(U @ MC.T, axis=1), minlength=24) / N)
    p = np.mean(occ, 0)
    return (float(np.mean(Ms)), float(p.max()),
            float(-(p[p > 0] * np.log(p[p > 0])).sum()))

res = {}
for BETA in (2, 10, 50):
    for name in ("full", "del1_s3", "nopref"):
        rows = [run_engine(P_of[name], BETA, s) for s in SEEDS]
        res[f"D_b{BETA}_{name}"] = {"M": float(np.mean([r[0] for r in rows])),
                                    "share": float(np.mean([r[1] for r in rows])),
                                    "ent": float(np.mean([r[2] for r in rows]))}
        r = res[f"D_b{BETA}_{name}"]
        print(f"BETA={BETA} {name}: M={r['M']:.3f} share={r['share']:.3f} ent={r['ent']:.2f}", flush=True)

verdicts = {}
for BETA in (2, 10, 50):
    k = f"b{BETA}"
    if res[f"D_{k}_nopref"]["M"] > 0.7:
        verdicts[k] = "DELIMITED"
    elif res[f"D_{k}_full"]["M"] < 0.30 and res[f"D_{k}_del1_s3"]["M"] > 0.70:
        verdicts[k] = "LAW_COPIED"
    else:
        verdicts[k] = "LAW_NOT_COPIED"
print("VERDICTS_D:", json.dumps(verdicts))
json.dump({"results": res, "verdicts": verdicts},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "competitive_engine_d.json"), "w"), indent=1)
