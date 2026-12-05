"""E11 / Priority-1 next: chiral substrate + direction-sensitive scoring.

E10c discovered the gauge/equivalence-class solution: on the near-
antipodally-symmetric dodeca19, effective uniform repulsion (c ~ -s)
assembles the REFLECTED form with equal M, because M is rotation-
invariant and orientation-blind (external audit, 2026-12-05: M(-u)=M(u)).

E11 forecloses the gauge freedom two ways at once:
 (a) CHIRAL substrate: 19 vertices chosen from the 600-cell, one from
     each of 19 of the 60 antipodal PAIRS -> P and -P are DISJOINT.
     The reflected solution concentrates on -P, a different set.
 (b) DIRECTION-SENSITIVE SCORE gamma = frac(near P) - frac(near -P),
     measured alongside M (audit's requested direction-sensitive payoff).

Harness identical to E10c (SignEngine source surgery, paired probes,
hillclimb ADAPT=20 PROBE=150, N=128 STEPS=6000 FIRST=1000).
Body: half repellers (9401..9403). Seeds 9201..9203 as before.

PRE-REGISTERED (fixed before running; gates for M SAME thresholds as E10c):
 CALIB: C2 open naive M>0.7; C1 repel naive M<0.30. Else null exit 2.
 C4 wrong-body record:          M < 0.35
 C5 same-body record:           M > 0.7  AND gamma > 0.2
 C3 adaptive (trajectory):      M > 0.7  AND gamma > 0.2   (reported
                                SEPARATELY from final competence per audit)
 C7 FINAL COMPETENCE (new):     freeze learner's final c, 3000-step run:
                                M > 0.7 AND gamma > 0.2
 C8 GAUGE PROBE (new, diagnostic not gate): c_inv = -c_learned vs body s;
     prediction: M may stay high but gamma < -0.2 (instrument detects the
     reflected solution on a chiral substrate).
 DEV_IDENTITY2 = per body: C5 gates AND C4 gate AND C7 gates.
 (C3 no longer caps the verdict; trajectory vs competence separated.)
"""
import sys, os, inspect, textwrap, json
import numpy as np
ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
import torch
from universality_test import UniversalEngine
from graphs import six00_cell

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
N, STEPS, FIRST, ADAPT, PROBE = 128, 6000, 1000, 20, 150

# ---- engine surgery (identical to E10) ----
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<e11step>", "exec"), _ns)

class SignEngine(UniversalEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent_sign = torch.ones(self.N, device=self.device)
    step = _ns["step"]

# ---- chiral substrate: 19 six00 vertices, no antipodal pair inside ----
_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64); V600 /= np.linalg.norm(V600, axis=1)[:, None]
key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
pairs = [(i, key[tuple(np.round(-V600[i], 6))]) for i in range(120)
         if i < key[tuple(np.round(-V600[i], 6))]]
assert len(pairs) == 60
pick = np.random.RandomState(1234).choice(60, 19, replace=False)
Pc = np.array([V600[pairs[p][0]] for p in pick])
# verify chirality: P and -P disjoint (min pairwise angle > 5 deg)
Gm = np.abs(Pc @ Pc.T); np.fill_diagonal(Gm, 0.0)
assert Gm.max() < 0.99, "antipodal pair leaked into P"

SEEDS = (9201, 9202, 9203)
BODY_SEEDS = (9401, 9402, 9403)

def body_signs(bs):
    rng = np.random.RandomState(bs)
    s = np.ones(N); s[rng.choice(N, N // 2, replace=False)] = -1.0
    return s

def new_eng(P, seed, signs):
    eng = SignEngine(N=N, device=DEV, steps=STEPS, manifold="s3",
                     topology="random", fatigue_type="gradual")
    Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
    Pt = Pt / (Pt.norm(dim=1, keepdim=True) + 1e-12)
    eng.prefs = Pt; eng.n_sub = Pt.shape[0]
    eng.fatigue = torch.zeros(N, eng.n_sub, device=DEV)
    torch.manual_seed(seed)
    eng.agent_sign = torch.tensor(signs, dtype=torch.float32, device=DEV)
    return eng

PP = torch.tensor(np.r_[Pc, -Pc], dtype=torch.float64, device=DEV)  # [P ; -P]

def score(eng, Ms, gs):
    u = eng.u_t.double()
    Ms.append(u.mean(0).norm().item())
    idx = (u @ PP.T).argmax(1)
    gs.append(((idx < len(Pc)).double().mean().item()
               - (idx >= len(Pc)).double().mean().item()))

def run(P, policy_fn, seed, signs, steps=None, learn=False):
    steps = steps or STEPS
    eng = new_eng(P, seed, signs)
    c = np.ones(N); Ms, gs = [], []
    for t in range(1, steps + 1):
        if policy_fn is not None and t % ADAPT == 0:
            c, _ = policy_fn(eng, c, signs, seed)
        eng.agent_sign = torch.tensor(c * signs, dtype=torch.float32, device=DEV)
        eng.step()
        if t >= FIRST:
            score(eng, Ms, gs)
    r = (float(np.mean(Ms)), float(np.mean(gs)))
    return (r, c) if learn else r

def paired_probes(eng, effA, effB):
    saved = (eng.u_t.clone(), eng.fatigue.clone(), eng.step_count)
    rng_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    def probe(eff):
        eng.agent_sign = torch.tensor(eff, dtype=torch.float32, device=DEV)
        ms, gs = [], []
        for _ in range(PROBE):
            eng.step(); score(eng, ms, gs)
        return float(np.mean(ms)), float(np.mean(gs))
    mA = probe(effA)
    eng.u_t, eng.fatigue, eng.step_count = saved
    torch.random.set_rng_state(rng_state)
    if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
    mB = probe(effB)
    eng.u_t, eng.fatigue, eng.step_count = saved
    torch.random.set_rng_state(rng_state)
    if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
    return mA, mB

def hillclimb(eng, c, signs, seed):
    g = torch.Generator(device=DEV); g.manual_seed(seed + int(eng.step_count))
    i = int(torch.randint(0, N, (1,), generator=g, device=DEV).item())
    c_try = c.copy(); c_try[i] *= -1
    a, b = paired_probes(eng, c_try * signs, c * signs)
    if a[0] > b[0]:
        return c_try, a
    return c, None

# ---- CALIBRATION ----
cal = {}
for seed in SEEDS:
    cal[seed] = {
        "C2_open_naive": run(Pc, None, seed, np.ones(N))[0],
        "C1_repel_naive": run(Pc, None, seed, body_signs(9401))[0]}
print("CALIB:", json.dumps(cal), flush=True)
ok = all(v["C2_open_naive"] > 0.7 and v["C1_repel_naive"] < 0.30 for v in cal.values())
if not ok:
    print("CALIBRATION FAIL -> logged null")
    json.dump({"calib": cal}, open(os.path.join(ROOT, "tegmark_bridge",
              "outputs", "e11_chiral.json"), "w"), indent=1)
    sys.exit(2)

res = {}
for bs in BODY_SEEDS:
    s = body_signs(bs); sp = body_signs(bs + 100)
    r = {"C1": run(Pc, None, 9201, s),
         "C2": run(Pc, None, 9201, np.ones(N))}
    (r["C3"], c_learned) = run(Pc, hillclimb, 9201, s, learn=True)
    _, c_wrong = run(Pc, hillclimb, 9201, sp, learn=True)
    r["C4"] = run(Pc, None, 9202, s * c_wrong)
    r["C5"] = run(Pc, None, 9202, s * c_learned)
    r["C7_final_competence"] = run(Pc, None, 9203, s * c_learned, steps=3000)
    r["C8_gauge_probe"] = run(Pc, None, 9203, -s * c_learned, steps=3000)
    r["c_learned_accuracy"] = float((c_learned * s > 0).mean())
    res[bs] = r
    print(f"body {bs}:", json.dumps(r), flush=True)

def gate(bs):
    r = res[bs]
    return (r["C5"][0] > 0.7 and r["C5"][1] > 0.2 and
            r["C4"][0] < 0.35 and
            r["C7_final_competence"][0] > 0.7 and r["C7_final_competence"][1] > 0.2)
dv2 = all(gate(bs) for bs in BODY_SEEDS)
print("DEV_IDENTITY2:", "POSITIVE" if dv2 else "not met")
json.dump({"calib": cal, "cells": res, "dev_identity2": dv2},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e11_chiral.json"), "w"), indent=1)
