"""Q8 — ENGINE-PHASE SWEEP: domain of validity of the Law of Absence.
All Law-of-Absence results so far sit at one engine phase
(steering_strength=0.707, exploration_noise=0.25, fatigue_rate=0.217).
Sweep the three steering-adjacent knobs and ask:
  L1 closure death robust? full600 must stay dead (M ~ noise floor 0.088)
     at every phase in the grid.
  L2 gap-form robust? del1_s3 must stay alive (M > 0.8) at every phase,
     OR we map the boundary where it dies.
  CALIB for Q6: separate scan of a BODY GAIN multiplier g on dodeca19:
     steering = 0.707*g; find HOST band (M>0.85) and KILL band (M<0.3)
     for the foreclosure factorial e9_foreclosure.py.
Grid: steering x noise x fatigue (45 pts) x 2 substrates x 2 seeds.
Run: python tegmark_bridge/q8_engine_phase.py
"""
import sys, os, json
import numpy as np
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
from d1_autopsy import make_engine
from graphs import six00_cell

_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64)
V600 = V600 / np.linalg.norm(V600, axis=1)[:, None]
victim3 = int(np.random.RandomState(103).randint(120))
keep = np.ones(120, bool); keep[victim3] = False
SUBS = {"full600": V600, "del1_s3": V600[keep]}

phi = (1 + 5 ** 0.5) / 2
dodeca = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dodeca = np.c_[dodeca, np.zeros(20)]
dodeca /= np.linalg.norm(dodeca, axis=1)[:, None]
P19 = dodeca[:-1]

N, STEPS, FIRST = 128, 3000, 500

def run(P, seed, ss=0.707, en=0.25, fr=0.217):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    eng.steering_strength = ss; eng.exploration_noise = en; eng.fatigue_rate = fr
    M = np.zeros(STEPS); cap = np.zeros(STEPS)
    for t in range(STEPS):
        eng.step()
        u = eng.u_t.cpu().numpy()
        m = u.mean(0); mm = np.linalg.norm(m)
        M[t] = mm; cap[t] = float((u @ (m / max(mm, 1e-9)) >= 0.5).mean())
    B = eng.hist_macro_basin[:, FIRST:STEPS].cpu().numpy()
    nb = int(B.max()) + 1
    occ = np.array([np.bincount(B[:, t], minlength=nb) for t in range(B.shape[1])]).astype(float)
    share = float(occ.max(1).mean() / N)
    return round(float(M[FIRST:].mean()), 4), round(float(cap[FIRST:].mean()), 4), share

res = {"phase_grid": [], "calib_gain": []}
SS = (0.35, 0.5, 0.707, 1.0, 1.4)
EN = (0.10, 0.25, 0.40)
FR = (0.10, 0.217, 0.40)
for sname, P in SUBS.items():
    for ss in SS:
        for en in EN:
            for fr in FR:
                Ms = [run(P, sd, ss, en, fr) for sd in (9101, 9102)]
                row = dict(sub=sname, steering=ss, noise=en, fatigue=fr,
                           M=round(float(np.mean([x[0] for x in Ms])), 4),
                           cap=round(float(np.mean([x[1] for x in Ms])), 4),
                           share=round(float(np.mean([x[2] for x in Ms])), 4))
                res["phase_grid"].append(row)
                print(row, flush=True)

# Q6 calibration: body gain on dodeca19 (steering = 0.707*g)
for g in (0.2, 0.3, 0.45, 0.6, 0.707, 0.85, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
    Ms = [run(P19, sd, 0.707 * g) for sd in (9101, 9102)]
    row = dict(g=g, M=round(float(np.mean([x[0] for x in Ms])), 4),
               cap=round(float(np.mean([x[1] for x in Ms])), 4),
               share=round(float(np.mean([x[2] for x in Ms])), 4))
    res["calib_gain"].append(row)
    print(row, flush=True)

# L1/L2 verdicts
dead = [r for r in res["phase_grid"] if r["sub"] == "full600" and r["M"] > 0.3]
alive = [r for r in res["phase_grid"] if r["sub"] == "del1_s3" and r["M"] < 0.5]
res["verdicts"] = dict(
    L1_closure_death_robust=len(dead) == 0,
    L2_gap_form_robust=len(alive) == 0,
    full600_M_range=[min(r["M"] for r in res["phase_grid"] if r["sub"] == "full600"),
                     max(r["M"] for r in res["phase_grid"] if r["sub"] == "full600")],
    del1_M_range=[min(r["M"] for r in res["phase_grid"] if r["sub"] == "del1_s3"),
                  max(r["M"] for r in res["phase_grid"] if r["sub"] == "del1_s3")],
    boundary_failures_full=dead[:10], boundary_failures_del1=alive[:10])
print(json.dumps(res["verdicts"], indent=1), flush=True)
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
                                 "q8_engine_phase.json"), "w"), indent=1)
print("WROTE q8_engine_phase.json")
