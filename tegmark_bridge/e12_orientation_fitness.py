"""E12 / orientation-defined fitness: can the learner be FORCED to know its body?

E11 finding (RESULTS 5.41): the c~s / c~-s gauge is NOT substrate
symmetry -- M is reflection-invariant for any substrate. The gauge lives
in the PAYOFF functional. E12 therefore changes the payoff, not the
substrate:

  fitness = M * max(gamma, 0)     (gamma = frac near P - frac near -P)

The chiral substrate from E11 is reused unchanged. Now the inverted
record (effective uniform repulsion, gamma ~ -0.9) scores ~ 0 fitness,
so hillclimbing pressure points ONLY at orientation-correct
organization -- which on this body requires effective drive = +1
everywhere, i.e. the literal learned record c ~ s (body knowledge).

PRE-REGISTERED (fixed before running):
 CALIB: C2 open-naive fit>0.55; C1 repeller-naive fit<0.10. Else null exit 2.
 C4 wrong-body frozen record:  fit < 0.15
 C5 same-body frozen record:   fit > 0.55 AND gamma > 0.5
 C7 final competence (frozen learner c, 3000 steps): fit > 0.55 AND gamma > 0.5
 C8 gauge probe (-c_learned vs body s): fit < 0.15
      (E11 predicts gamma~-0.9 -> fit~0; diagnostic that payoff now forecloses)
 C9 LITERALITY (the new core gate): c_learned accuracy vs body s > 0.7
      for at least 2 of 3 bodies (learner discovered literal body signs;
      the inverted-gauge solution must NOT be the found solution).
 C3 adaptive trajectory fit: REPORTED separately (audit separation:
      trajectory vs final competence); does not cap the verdict.
 DEV_IDENTITY3 = per body: C5 gates AND C7 gates AND C4 gate AND C8 gate.
   plus C9 literality across bodies.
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

# ---- engine surgery (identical to E10/E11) ----
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<e12step>", "exec"), _ns)

class SignEngine(UniversalEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent_sign = torch.ones(self.N, device=self.device)
    step = _ns["step"]

# ---- chiral substrate (identical construction to E11) ----
_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64); V600 /= np.linalg.norm(V600, axis=1)[:, None]
key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
pairs = [(i, key[tuple(np.round(-V600[i], 6))]) for i in range(120)
         if i < key[tuple(np.round(-V600[i], 6))]]
assert len(pairs) == 60
pick = np.random.RandomState(1234).choice(60, 19, replace=False)
Pc = np.array([V600[pairs[p][0]] for p in pick])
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

PP = torch.tensor(np.r_[Pc, -Pc], dtype=torch.float64, device=DEV)

def score(eng, Ms, gs):
    u = eng.u_t.double()
    Ms.append(u.mean(0).norm().item())
    idx = (u @ PP.T).argmax(1)
    gs.append(((idx < len(Pc)).double().mean().item()
               - (idx >= len(Pc)).double().mean().item()))

def fit_of(m, g):
    return float(m) * max(0.0, float(g))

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
    m, g = float(np.mean(Ms)), float(np.mean(gs))
    r = (m, g, fit_of(m, g))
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
        m, g = float(np.mean(ms)), float(np.mean(gs))
        return m, g, fit_of(m, g)
    A = probe(effA)
    eng.u_t, eng.fatigue, eng.step_count = saved
    torch.random.set_rng_state(rng_state)
    if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
    B = probe(effB)
    eng.u_t, eng.fatigue, eng.step_count = saved
    torch.random.set_rng_state(rng_state)
    if cuda_state is not None: torch.cuda.set_rng_state_all(cuda_state)
    return A, B

def hillclimb(eng, c, signs, seed):
    # ORIENTATION-DEFINED FITNESS: compare on fit = M*max(gamma,0), not M.
    g = torch.Generator(device=DEV); g.manual_seed(seed + int(eng.step_count))
    i = int(torch.randint(0, N, (1,), generator=g, device=DEV).item())
    c_try = c.copy(); c_try[i] *= -1
    A, B = paired_probes(eng, c_try * signs, c * signs)
    if A[2] > B[2]:
        return c_try, A
    return c, None

# ---- CALIBRATION ----
cal = {}
for seed in SEEDS:
    cal[seed] = {
        "C2_open_naive": run(Pc, None, seed, np.ones(N)),
        "C1_repel_naive": run(Pc, None, seed, body_signs(9401))}
print("CALIB:", json.dumps(cal), flush=True)
ok = all(v["C2_open_naive"][2] > 0.55 and v["C1_repel_naive"][2] < 0.10
         for v in cal.values())
if not ok:
    print("CALIBRATION FAIL -> logged null")
    json.dump({"calib": cal}, open(os.path.join(ROOT, "tegmark_bridge",
              "outputs", "e12_orient.json"), "w"), indent=1)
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
    return (r["C5"][2] > 0.55 and r["C5"][1] > 0.5 and
            r["C7_final_competence"][2] > 0.55 and r["C7_final_competence"][1] > 0.5 and
            r["C4"][2] < 0.15 and
            r["C8_gauge_probe"][2] < 0.15)
gates_ok = all(gate(bs) for bs in BODY_SEEDS)
literal = sum(1 for bs in BODY_SEEDS if res[bs]["c_learned_accuracy"] > 0.7)
dv3 = gates_ok and literal >= 2
print("DEV_IDENTITY3:", "POSITIVE" if dv3 else "not met",
      f"(gates {sum(gate(b) for b in BODY_SEEDS)}/3 bodies, literality {literal}/3)")
json.dump({"calib": cal, "cells": res, "dev_identity3": dv3,
           "gates_ok": {str(b): gate(b) for b in BODY_SEEDS},
           "literality": literal},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e12_orient.json"), "w"), indent=1)
