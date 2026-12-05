"""D5: missing-ingredient test -- history-bearing fatigue in a foreign competitive engine.

§5.39: two foreign competitive-selection variants (capacity WTA, density
discount) are gap-blind: M(full)=M(del1) identically, no cascade at any
strength. The named missing-ingredient candidate was "per-agent x per-
subject fatigue memory with first-arrival steering (rival removal with
HISTORY), not per-step capacity". D2-D4 (§5.46-5.48) established the
complementary NEGATIVE constraint: permanent body-side history is
insufficient for substrate individuation WHEN a bearer attractor exists
(attractor convergence washes it out). D5 tests the attractor-free side:
does the named history channel SUFFICE to transfer the Law of Absence to
a foreign engine?

Design: §5.39 variant D code verbatim (density-discount attractor, no
FourD dynamics), with the fatigue channel swapped across arms. Same
apparatus: 600-cell full vs del1_s3 (same d3 seed 103), 24-cone grid,
N=128, STEPS=3000, FIRST=500, DT/GAMMA/SIG identical, seeds 9201-9203.

ARMS:
  global_ema  (beta=10): variant D verbatim -- REPRODUCTION control,
               expected LAW_NOT_COPIED (expect M ~0.013-0.019).
  global_perm (beta 2/10/50): shared occupancy rho accumulates with NO
               decay -- tests permanence ALONE (collective memory).
  agent_trans (beta 2/10/50): per-agent fatigue with FULL recovery --
               q = current-step visit indicator only. Tests per-agent
               WITHOUT history.
  agent_perm  (beta 2/10/50): q[i,v] += 1 for the (agent, chosen
               subject) pair each step, NEVER decays -- the named
               candidate: per-agent x per-subject rival removal with
               history + first-arrival steering (fresh q=0 subjects are
               maximally attractive).

PRE-REGISTERED GATES IDENTICAL to §5.31/§5.39 (no gate movement):
  NOPREF M > 0.7 -> DELIMITED;
  LAW_COPIED iff M(full) < 0.30 and M(del1_s3) > 0.70;
  else LAW_NOT_COPIED. Report ΔM = M(del1) - M(full) per arm.

PRE-REGISTERED PREDICTIONS:
  P1 global_ema and agent_trans: LAW_NOT_COPIED at every beta (controls).
  P2 global_perm: LAW_NOT_COPIED at every beta (permanence alone,
     collective, insufficient).
  P3 agent_perm: LAW_COPIED at >=1 beta (the named channel suffices)
     -> verdict MECHANISM_CONFIRMED; else MECHANISM_NOT_CONFIRMED.
GOALPOST DISCIPLINE (compliance with §5.39 stop rule): this is the LAST
competitive-engine experiment either way. If P3 fails, the missing-
ingredient hypothesis is logged as NOT CONFIRMED and the Law's confirmed
domain closes at FourD-class fatigue-steered engines, UNCONFIRMED for
generalization -- no further variants.

Dual-lane execution: local 5090 CPU + X99 Linux (independent machine);
numpy RandomState is deterministic across machines so the runs are
cross-machine replication checks of the SAME cells.
"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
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

def run_engine(P, BETA, seed, mode):
    rng = np.random.RandomState(seed)
    U = rng.normal(size=(N, 4)); U /= np.linalg.norm(U, axis=1)[:, None]
    Ms, occ = [], []
    if P is not None:
        n_sub = len(P)
        if mode in ("global_ema", "global_perm"):
            rho = np.full(n_sub, N / n_sub)
        if mode in ("agent_perm",):
            q = np.zeros((N, n_sub))
    for t in range(1, STEPS + 1):
        drive = np.zeros_like(U)
        if P is not None:
            S = U @ P.T
            if mode in ("global_ema", "global_perm"):
                D = S / (1.0 + BETA * rho)
            elif mode == "agent_trans":
                D = S / (1.0 + BETA * np.asarray(latest, dtype=np.float64)) \
                    if t > 1 else S
            elif mode == "agent_perm":
                D = S / (1.0 + BETA * q)
            a = D.argmax(1)
            V = P[a]
            drive = GAMMA * (V - (V * U).sum(1, keepdims=True) * U)
            cnt = np.bincount(a, minlength=n_sub)
            if mode == "global_ema":
                rho = 0.95 * rho + 0.05 * cnt
            elif mode == "global_perm":
                rho = rho + cnt
            elif mode == "agent_trans":
                latest = np.zeros((N, n_sub), dtype=bool)
                latest[np.arange(N), a] = True
            elif mode == "agent_perm":
                q[np.arange(N), a] += 1.0
        U = U + DT * (drive + tangent_noise(U, SIG, rng))
        U /= np.linalg.norm(U, axis=1)[:, None]
        if t >= FIRST:
            Ms.append(np.linalg.norm(U.mean(0)))
            occ.append(np.bincount(np.argmax(U @ MC.T, axis=1), minlength=24) / N)
    p = np.mean(occ, 0)
    return (float(np.mean(Ms)), float(p.max()),
            float(-(p[p > 0] * np.log(p[p > 0])).sum()))

ARMS = [("global_ema", (10,)), ("global_perm", (2, 10, 50)),
        ("agent_trans", (2, 10, 50)), ("agent_perm", (2, 10, 50))]

res = {}
for mode, betas in ARMS:
    for BETA in betas:
        key = f"{mode}_b{BETA}"
        for name in ("full", "del1_s3", "nopref"):
            rows = [run_engine(P_of[name], BETA, s, mode) for s in SEEDS]
            r = {"M": float(np.mean([x[0] for x in rows])),
                 "share": float(np.mean([x[1] for x in rows])),
                 "ent": float(np.mean([x[2] for x in rows]))}
            res[f"{key}_{name}"] = r
        print(f"{key}: full M={res[f'{key}_full']['M']:.3f} "
              f"del1 M={res[f'{key}_del1_s3']['M']:.3f} "
              f"dM={res[f'{key}_del1_s3']['M']-res[f'{key}_full']['M']:+.3f} "
              f"nopref M={res[f'{key}_nopref']['M']:.3f}", flush=True)

verdicts = {}
for mode, betas in ARMS:
    for BETA in betas:
        k = f"{mode}_b{BETA}"
        if res[f"{k}_nopref"]["M"] > 0.7:
            verdicts[k] = "DELIMITED"
        elif res[f"{k}_full"]["M"] < 0.30 and res[f"{k}_del1_s3"]["M"] > 0.70:
            verdicts[k] = "LAW_COPIED"
        else:
            verdicts[k] = "LAW_NOT_COPIED"
        print(f"VERDICT {k}: {verdicts[k]}", flush=True)

p1 = all(verdicts[f"{m}_b{b}"] == "LAW_NOT_COPIED"
         for m in ("global_ema", "agent_trans") for b in ((10,) if m == "global_ema" else (2, 10, 50)))
p2 = all(verdicts[f"global_perm_b{b}"] == "LAW_NOT_COPIED" for b in (2, 10, 50))
p3 = any(verdicts[f"agent_perm_b{b}"] == "LAW_COPIED" for b in (2, 10, 50))
print(f"P1 controls not-copied: {'PASS' if p1 else 'FAIL'}")
print(f"P2 permanence-alone not-copied: {'PASS' if p2 else 'FAIL'}")
print(f"P3 per-agent-permanent COPIED at >=1 beta: {'PASS' if p3 else 'FAIL'}")
print("VERDICT_D5:", "MECHANISM_CONFIRMED" if (p1 and p2 and p3)
      else "MECHANISM_NOT_CONFIRMED" if not p3 else "CONTROLS_BROKEN")
os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
json.dump({"results": res, "verdicts": verdicts,
           "P1": p1, "P2": p2, "P3": p3},
          open(os.path.join(HERE, "outputs", "d5_fatigue_channel.json"), "w"), indent=1)
