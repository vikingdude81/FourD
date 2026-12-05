"""E10 / Priority-3: body-specific payoff — can a dynamical system become
dependent on its own incorporated history? (developmental identity)

E9/E9b null: no SCALAR body parameter can foreclose the structural route,
because uniform policies survive homogeneous bodies. E10 blocks the
structural escape BY CONSTRUCTION: the body is HETEROGENEOUS — a fixed
random half of the agents have their preference-drive SIGN FLIPPED
(repellers). No uniform bearer policy can fix this; recovery requires
per-agent incorporated knowledge c_i matching s_i.

Body:  s_i in {+-1}^N fixed per seed (half -1).
Bearer record: c_i in {+-1}^N (steering multipliers), starts all +1.
Task: maintain form (maximize rotation-invariant M).
Adaptation: hill-climb one c_i flip per interval, keep iff probe M improves.

CALIBRATION (fixed before cells): C2 open body (all +1), naive policy:
M > 0.7; C1 repeller body, naive policy: M < 0.30. Else logged null, exit 2.

CELLS (pre-registered; seeds 3 x body seeds 9401..9403):
 C1 repeller body, frozen naive c=+1      (expect fail: force cancellation)
 C2 open body,     frozen naive c=+1      (control: pass)
 C3 repeller body, ADAPTIVE bearer hill-climbs c  (expect: incorporation)
 C4 repeller body, c transplanted from DIFFERENT body s' (expect fail)
 C5 repeller body, c transplanted from SAME body s (expect pass)
 C6 c learned on body s, tested on body with 25% signs flipped (partial)
VERDICT DEV_IDENTITY: per-seed M(C5)>0.7 AND M(C4)<0.35 AND M(C3)>0.7
  -> bearer-specific developmental identity POSITIVE in FourD.

E10b (this file, 2026-12-05) = bug fixes only, gates unchanged: C4 wired
as s*c_wrong per pre-registered intent (E10 scored the wrong-body record
against its own training body); hill-climb probes paired via common random
numbers (identical policy, reduced measurement noise). Output goes to
outputs/e10b_body_signs.json; E10 original null preserved.
"""
import sys, os, inspect, textwrap, json
import numpy as np
ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
import torch
from universality_test import UniversalEngine
from d1_autopsy import make_engine

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
N, STEPS, FIRST, ADAPT, PROBE = 128, 6000, 1000, 20, 150  # E10c: resource budget only (ADAPT 50->20, PROBE 100->150); gates unchanged

# --- engine subclass with per-agent drive signs, built by source surgery so
#     the equations stay IDENTICAL to the shipped engine (fidelity rule). ---
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<e10step>", "exec"), _ns)

class SignEngine(UniversalEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent_sign = torch.ones(self.N, device=self.device)
    step = _ns["step"]

def run(P, body_seed, policy_fn, seed, signs=None):
    eng = SignEngine(N=N, device=DEV, steps=STEPS, manifold="s3",
                     topology="random", fatigue_type="gradual")
    Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
    Pt = Pt / (Pt.norm(dim=1, keepdim=True) + 1e-12)
    eng.prefs = Pt
    eng.n_sub = Pt.shape[0]
    eng.fatigue = torch.zeros(N, eng.n_sub, device=DEV)
    torch.manual_seed(seed)
    if signs is None:
        signs = np.ones(N)
    eng.agent_sign = torch.tensor(signs, dtype=torch.float32, device=DEV)
    c = np.ones(N)
    Ms = []
    for t in range(1, STEPS + 1):
        if policy_fn is not None and t % ADAPT == 0:
            c, probe_M = policy_fn(eng, c, signs, seed)
        eng.agent_sign = torch.tensor(c * signs, dtype=torch.float32, device=DEV)
        eng.step()
        if t >= FIRST:
            Ms.append(eng.u_t.mean(0).norm().item())
    return float(np.mean(Ms)), c

def paired_probes(eng, effA, effB):
    """Common-random-numbers paired probes: both configurations probed from
    the identical state with the identical RNG stream (E10b fix: same policy,
    less measurement noise)."""
    saved = (eng.u_t.clone(), eng.fatigue.clone(), eng.step_count)
    rng_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    def probe(eff):
        eng.agent_sign = torch.tensor(eff, dtype=torch.float32, device=DEV)
        ms = []
        for _ in range(PROBE):
            eng.step(); ms.append(eng.u_t.mean(0).norm().item())
        return float(np.mean(ms))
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
    m_try, m_cur = paired_probes(eng, c_try * signs, c * signs)
    if m_try > m_cur:
        return c_try, m_try
    return c, None

# --- substrate: dodeca19 (same construction as B4) ---
phi = (1 + 5 ** 0.5) / 2
dodeca = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dodeca = np.c_[dodeca, np.zeros(20)]
dodeca /= np.linalg.norm(dodeca, axis=1)[:, None]
P19 = dodeca[:-1]
assert len(P19) == 19

SEEDS = (9201, 9202, 9203)
BODY_SEEDS = (9401, 9402, 9403)

def body_signs(bs):
    rng = np.random.RandomState(bs)
    s = np.ones(N); s[rng.choice(N, N // 2, replace=False)] = -1.0
    return s

# ---- CALIBRATION (abort gate) ----
cal = {}
for seed in SEEDS:
    cal[seed] = {
        "C2_open_naive": run(P19, 0, None, seed, signs=np.ones(N))[0],
        "C1_repel_naive": run(P19, 0, None, seed, signs=body_signs(9401))[0],
    }
print("CALIB:", json.dumps(cal))
ok = all(v["C2_open_naive"] > 0.7 and v["C1_repel_naive"] < 0.30 for v in cal.values())
if not ok:
    print("CALIBRATION FAIL: naive open/repeller contrast not achieved -> logged null")
    json.dump({"calib": cal}, open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e10c_body_signs.json"), "w"), indent=1)
    sys.exit(2)

res = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    sp = body_signs(bs + 100)  # different body
    r = {"C1": run(P19, bs, None, 9201, signs=s)[0],
         "C2": run(P19, bs, None, 9201, signs=np.ones(N))[0],
         "C3": run(P19, bs, hillclimb, 9201, signs=s)[0]}
    # learn on body s (C3 policy) -> capture c via adapted run
    _, c_learned = run(P19, bs, hillclimb, 9201, signs=s)
    # bearer learned on a DIFFERENT body s'
    _, c_wrong = run(P19, bs + 100, hillclimb, 9201, signs=sp)
    # proper C4/C5/C6: freeze policy: effective signs = c*sgn; a bearer record
    # learned on the wrong body mismatches wherever the bodies differ:
    r["C4"] = run(P19, bs, None, 9202, signs=s * c_wrong)[0]  # E10b fix: wrong-body record against body s
    r["C5"] = run(P19, bs, None, 9202, signs=s * c_learned)[0]
    s6 = s.copy(); flip = np.random.RandomState(bs + 7).choice(N, N // 4, replace=False); s6[flip] *= -1
    r["C6_25pct_body_shift"] = run(P19, bs, None, 9202, signs=s6 * c_learned)[0]
    r["c_learned_accuracy"] = float((c_learned * s > 0).mean())
    res[bs] = r
    print(f"body {bs}:", json.dumps(r))

dv = all(res[bs]["C5"] > 0.7 and res[bs]["C4"] < 0.35 and res[bs]["C3"] > 0.7 for bs in BODY_SEEDS)
print("DEV_IDENTITY:", "POSITIVE" if dv else "not met")
json.dump({"calib": cal, "cells": res, "dev_identity": dv},
          open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e10c_body_signs.json"), "w"), indent=1)
