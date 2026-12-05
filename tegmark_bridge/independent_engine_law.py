"""PRIORITY-1 / Independent dynamical engines vs the Law of Absence.

Question: is closure-death / absence-hostability a property of FourD's
equations, or of a broader class of dynamical systems?

Two FOREIGN engines (no fatigue, no sub-basin competition, no FourD code
reuse in the dynamics) drive N=128 unit agents on S^3, measured with the
IDENTICAL apparatus: fixed 24-cone s3 grid, occupancy distribution,
mean resultant M, cap; noise floor 1/sqrt(128) = 0.088.

  Engine K (Kuramoto-like, mean field):
    du_i = K*(m - (m.u_i)u_i) + g*(v*(u_i) - (v*.u_i)u_i) + tangent noise
    v*(u) = nearest preference vertex. K scanned {0, 0.1, 0.5, 1.0}.
  Engine V (Vicsek-like, top-8 alignment + preference pull + angular noise).

Substrates: full 600-cell (closed), del1_s3 (E8 seed-103 deletion),
NOPREF (g=0: spontaneous-order baseline). Seeds 9201-9203, 3000 steps.

PRE-REGISTERED VERDICT LOGIC (fixed before running):
  BOUNDARY GATE per (engine,K): if NOPREF M > 0.7 the engine supplies its
    own symmetry breaking -> that cell is DELIMITED (the Law's preference-
    geometry term is non-load-bearing there). NOT a refutation (external
    audit point, 2026-12-05: spontaneous-symmetry-breaking engines organize
    regardless of preference geometry).
  LAW TEST per non-delimited cell: LAW_COPIED iff M(full) < 0.30 and
    M(del1_s3) > 0.70. Else LAW_NOT_COPIED for that cell.
  OVERALL: LAW EXTENDS if >=1 cell per engine (K>0) is LAW_COPIED;
    if all coupling cells are DELIMITED, verdict is LAW-SCOPED: absence is
    load-bearing only for dynamics that do not break symmetry themselves.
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
V600 = m6["vertices"].astype(np.float64)
V600 = V600 / np.linalg.norm(V600, axis=1)[:, None]
d3 = int(np.random.RandomState(103).randint(120))
mask = np.ones(120, bool); mask[d3] = False
P_of = {"full": V600, "del1_s3": V600[mask], "nopref": None}

MC = make_macro_centers("s3", 24, "cpu").numpy().astype(np.float64)
MC = MC / np.linalg.norm(MC, axis=1)[:, None]

def tangent_noise(U, sig, rng):
    z = rng.normal(size=U.shape)
    z -= (z * U).sum(1, keepdims=True) * U
    return sig * z

def pref_pull(U, P):
    s = U @ P.T
    v = P[np.argmax(s, axis=1)]
    return v - (v * U).sum(1, keepdims=True) * U

def run_engine(kind, P, K, seed):
    rng = np.random.RandomState(seed)
    U = rng.normal(size=(N, 4)); U /= np.linalg.norm(U, axis=1)[:, None]
    Ms, occ = [], []
    for t in range(1, STEPS + 1):
        if kind == "K":
            m = U.mean(0)
            couple = K * (m - (m * U).sum(1, keepdims=True) * U)
        else:  # V: top-8 neighbours by dot
            A = U @ U.T; np.fill_diagonal(A, -2)
            nb = np.argsort(-A, axis=1)[:, :8]
            meanN = U[nb].mean(1)
            meanN /= np.linalg.norm(meanN, axis=1)[:, None]
            couple = K * (meanN - U)
        drive = couple.copy()
        if P is not None:
            drive = drive + GAMMA * pref_pull(U, P)
        U = U + DT * (drive + tangent_noise(U, SIG, rng))
        U /= np.linalg.norm(U, axis=1)[:, None]
        if t >= FIRST:
            Ms.append(np.linalg.norm(U.mean(0)))
            occ.append(np.bincount(np.argmax(U @ MC.T, axis=1), minlength=24) / N)
    M = float(np.mean(Ms))
    p = np.mean(occ, 0)
    share = float(p.max())
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return M, share, ent

res = {}
for kind in ("K", "V"):
    for K in (0.0, 0.1, 0.5, 1.0):
        for name in ("full", "del1_s3", "nopref"):
            rows = [run_engine(kind, P_of[name], K, s) for s in SEEDS]
            M = float(np.mean([r[0] for r in rows]))
            res[f"{kind}_K{K}_{name}"] = {
                "M": M, "share": float(np.mean([r[1] for r in rows])),
                "ent": float(np.mean([r[2] for r in rows]))}
            print(f"{kind} K={K} {name}: M={M:.3f} share={res[f'{kind}_K{K}_{name}']['share']:.3f} ent={res[f'{kind}_K{K}_{name}']['ent']:.2f}", flush=True)

verdicts = {}
for kind in ("K", "V"):
    for K in (0.0, 0.1, 0.5, 1.0):
        key = f"{kind}_K{K}"
        nop = res[f"{key}_nopref"]["M"]
        if nop > 0.7:
            verdicts[key] = "DELIMITED"
        elif res[f"{key}_full"]["M"] < 0.30 and res[f"{key}_del1_s3"]["M"] > 0.70:
            verdicts[key] = "LAW_COPIED"
        else:
            verdicts[key] = "LAW_NOT_COPIED"
print("VERDICTS:", json.dumps(verdicts))
json.dump({"results": res, "verdicts": verdicts},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "independent_engine_law.json"), "w"), indent=1)
