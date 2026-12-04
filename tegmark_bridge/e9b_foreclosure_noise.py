"""E9b / Q6-v2 — ADAPTIVE-FORECLOSURE with BODY = NOISE LOAD.
E9 v1 (e9_foreclosure.py) calibration: gain multiplier g in 0.3..3.0 never
kills the dodeca19 form (M 0.82-0.98) -> gain is not a load-bearing body
parameter; structural route cannot be foreclosed through it. LOGGED NULL.
Q8 phase map shows what DOES bend the form: exploration noise
(0.4 -> M 0.85 at steering 0.707, 0.80 at steering 1.0) and low steering
helps under noise (steering 0.35 + noise 0.4 -> M 0.93). So:

  BODY theta_b = exploration-noise multiplier: eng.exploration_noise = 0.25*theta_b
  BEARER record c = steering multiplier: eng.steering_strength = 0.707*c
  TASK = maintain invariant M (form maintenance).
  Adaptation = hill-climb c against measured M (same as v1).

CALIB (fixed before cells): 2D scan noise x steering on dodeca19; require
theta_kill with M(theta_kill, c=1) < 0.3 AND some c*!=1 with M(theta_kill,c*) > 0.8.
If no such pair: logged null "form not foreclosable by noise either", exit 3.

CELLS/VERDICTS: identical to e9 v1 pre-registration (C1-C6; DEV_IDENTITY
requires per-seed M(C5)-M(C4)>=0.40, M(C5)>0.8, M(C4)<0.5).
Run: python tegmark_bridge/e9b_foreclosure_noise.py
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

def run_fixed(theta_b, c, seed, steps=STEPS):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", N, steps, P19, "s3")
    eng.exploration_noise = 0.25 * theta_b
    eng.steering_strength = 0.707 * c
    Ms = np.zeros(steps)
    for t in range(steps):
        eng.step()
        u = eng.u_t.cpu().numpy()
        Ms[t] = np.linalg.norm(u.mean(0))
    return float(Ms[FIRST:steps].mean())

def run_adaptive(theta_b, seed, c0=1.0, adapt_every=100, probe=100, sd_prop=0.25):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    rng = np.random.RandomState(seed)
    eng = make_engine("cuda:0", N, STEPS, P19, "s3")
    eng.exploration_noise = 0.25 * theta_b
    eng.steering_strength = 0.707 * c0
    c = c0
    Ms = np.zeros(STEPS)
    for t in range(STEPS):
        eng.step()
        u = eng.u_t.cpu().numpy()
        Ms[t] = np.linalg.norm(u.mean(0))
        if FIRST <= t < STEPS - probe and (t - FIRST) % adapt_every == 0:
            base = Ms[t-probe:t].mean()
            c_try = c * float(np.exp(rng.randn() * sd_prop))
            old = eng.steering_strength
            eng.steering_strength = 0.707 * c_try
            trial = 0.0
            for _ in range(probe):
                eng.step()
                uu = eng.u_t.cpu().numpy()
                trial += np.linalg.norm(uu.mean(0))
            trial /= probe
            if trial > base:
                c = c_try
            else:
                eng.steering_strength = old
            Ms[t:t+probe] = np.nan
    fin = Ms[FIRST:][~np.isnan(Ms[FIRST:])]
    return float(fin.mean()), round(c, 4)

# ---- calibration 2D ----
calib = []
theta_kill = None; c_good = None; theta_host = 1.0
for th in (0.5, 1.0, 2.0, 3.0, 4.0):
    for c in (0.1, 0.2, 0.35, 0.5, 0.707, 1.0, 1.4, 2.0):
        M = float(np.mean([run_fixed(th, c, sd, steps=2000) for sd in (9301, 9302)]))
        calib.append(dict(theta=th, c=c, M=round(M, 4)))
        print("calib", calib[-1], flush=True)
deads = [x for x in calib if x["M"] < 0.3 and x["c"] == 1.0]
if deads:
    theta_kill = min(x["theta"] for x in deads)
    resc = [x for x in calib if x["theta"] == theta_kill and x["M"] > 0.8 and x["c"] != 1.0]
    if resc:
        c_good = min(resc, key=lambda x: abs(np.log(x["c"])))["c"]
if theta_kill is None or c_good is None:
    json.dump({"calib": calib, "note": "no foreclosable body/noise pair found"},
              open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e9b_foreclosure.json"), "w"), indent=1)
    print("NO FORECLOSABLE PAIR — logged null; verdict = BODY-INDEPENDENCE OF STRUCTURAL ROUTE (noise)")
    sys.exit(0)
print(f"THETA_KILL={theta_kill} C_GOOD={c_good}", flush=True)

res = {"calib": calib, "THETA_KILL": theta_kill, "C_GOOD": c_good}
def cell(name, fn):
    vals = [round(x, 4) for x in (fn(sd) for sd in SEEDS)]
    res["cells"] = res.get("cells", {}); res["cells"][name] = vals
    print(name, vals, flush=True)
    return vals

c1 = cell("C1_open_frozen", lambda sd: run_fixed(theta_host, 1.0, sd))
c2 = cell("C2_kill_frozen", lambda sd: run_fixed(theta_kill, 1.0, sd))
c3vals = []; cAdapt = []
for sd in SEEDS:
    M, cf = run_adaptive(theta_kill, sd); c3vals.append(round(M, 4)); cAdapt.append(cf)
res["cells"]["C3_kill_adaptive"] = c3vals; res["adapt_c_final"] = cAdapt
print("C3", c3vals, "c_final", cAdapt, flush=True)
# own vs wrong bearer records
bA = cAdapt  # adapted on body A (theta_kill)
bB = []
theta_B = theta_kill * 2.0
for sd in SEEDS:
    _, cf = run_adaptive(theta_B, sd); bB.append(cf)
res["bearerB_c"] = bB
c4 = cell("C4_kill_wrongbearer", lambda sd: run_fixed(theta_kill, bB[SEEDS.index(sd)], sd))
c5 = cell("C5_kill_ownbearer", lambda sd: run_fixed(theta_kill, bA[SEEDS.index(sd)], sd))
c6 = cell("C6_open_wrongbearer", lambda sd: run_fixed(theta_host, bB[SEEDS.index(sd)], sd))

m = lambda v: float(np.mean(v))
fv = m(c2) < 0.3 and m(c1) > 0.8
per = [c5[i] - c4[i] >= 0.40 and c5[i] > 0.8 and c4[i] < 0.5 for i in range(len(SEEDS))]
verdicts = dict(FORECLOSURE_VALID=fv, ESCAPE_POSITIVE=m(c3vals) > 0.7,
                DEV_IDENTITY_POSITIVE=bool(fv and all(per)), per_seed_dev=per,
                means={k: round(m(v), 4) for k, v in res["cells"].items()})
res["verdicts"] = verdicts
print(json.dumps(verdicts, indent=1), flush=True)
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e9b_foreclosure.json"), "w"), indent=1)
print("WROTE e9b_foreclosure.json")
