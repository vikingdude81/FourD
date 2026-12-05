"""D3: permanentized body-side fatigue (D-series final).

D2/D2b: bearer-path history does NOT individuate the substrate (attractor
convergence). D4: gate order leaves zero substrate trace. Both routes that
perturb the BEARER-path or the GATE schedule wash out. The remaining
route to substrate-side identity is history written into the BODY/cloud
dynamics itself: a permanent change in the agent ensemble's responsiveness
that persists after the bearer re-converges.

D3 pre-registration (this file, committed before any run):
Harness = D2 SignEngine exactly (600-cell P0, use-drift ETA=0.002,
addition K/DMIN/W/CAP, bearer D1 rule theta=7 beta=0.9 eps=0.15).

BODY STATE: permanent per-agent gain g_i (init 1.0). History injection:
H2 at step 500 permanently sets g_i = 0.25 for a fixed 20% subset
(subset drawn from the same rng stream in every cell, so cells differ
ONLY in whether damage was applied). g never recovers. Agent drive is
scaled by g: eng.agent_sign = (c * signs) * g.

CELLS (3 bodies 9401-9403, engine seed 9201, 6000 steps):
  PRIMARY regime: plastic substrate, SIGMA=inf (never freezes -- D2b
  regime, maximal exposure of the substrate to the body-side damage).
  H1 clean (g=1 always); H2 damaged-at-500.
  Bearer c re-converges under both (the enacted rule still reads q).
  Probes (fresh engine, g=1 -- tests what the DEVELOPMENT left in P and
  c, not what the damage does to a live engine): probe_pair as in D2.
  T0 (c_A, P_A), T0' (c_B, P_B), T2 (c_A, P_fresh), T4 (c_A, P_B).
  TIMING CONTROL: same H1/H2 pair with SIGMA=1500 (freeze ~step 220,
  BEFORE damage at 500 -- smoke run already showed disp = 0.0000 in
  this regime; the damage arrives after the substrate has consolidated
  and cannot move it). Control disp reported, not gated.

GATES (pre-registered):
  P1 SUBSTRATE-MEMORY: disp_matched(unit(P_A), unit(P_B)) > 0.05 with
     BOTH bearer accuracies > 0.95, for >= 2/3 bodies.
  P2 SUBSTRATE-SPECIFIC HOSTING (the discovery D2 could not produce):
     |fit(c_A,P_A) - fit(c_A,P_B)| >= 0.05, for >= 2/3 bodies -- the
     substrate built under one body history hosts that history worse for
     another, i.e. body-side history individuated the space.
  P3 bearer-locality control: fit(c_A, P_fresh) > 0.55 (predicted 3/3;
     bearer record still carries orientation knowledge).
  Verdicts: P1+P2 -> POSITIVE (substrate-side developmental identity
  achievable via permanent body-side plasticity); P1 fail -> NULL
  (convergence also forecloses permanent body damage); other -> MIXED.
  §5.39 note: if POSITIVE, the missing ingredient in competitive engines
  is permanentized, history-irreversible body change.
"""
import sys, os, json
import numpy as np
ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
import torch
from universality_test import UniversalEngine
from graphs import six00_cell

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
N, STEPS, FIRST = 128, 6000, 1000
BETA, THETA, EPS = 0.9, 7.0, 0.15
ETA, K, DMIN, W, CAP = 0.002, 16, 0.45, 250, 24
SIGMA_FROZEN = 1500
SIGMA_PLASTIC = 10**9
DAMAGE_STEP, DAMAGE_GAIN, DAMAGE_FRAC = 500, 0.25, 0.20

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d3step>", "exec"), _ns)

class SignEngine(UniversalEngine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.agent_sign = torch.ones(self.N, device=self.device)
    step = _ns["step"]

_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64); V600 /= np.linalg.norm(V600, axis=1)[:, None]
key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
pairs = [(i, key[tuple(np.round(-V600[i], 6))]) for i in range(120)
         if i < key[tuple(np.round(-V600[i], 6))]]
assert len(pairs) == 60
PICK = np.random.RandomState(1234).choice(60, 19, replace=False)
P0 = np.array([V600[pairs[p][0]] for p in PICK])

BODY_SEEDS = (9401, 9402, 9403)
SEED = 9201
PROBE_SEED = 9202

def body_signs(bs):
    rng = np.random.RandomState(bs)
    s = np.ones(N); s[rng.choice(N, N // 2, replace=False)] = -1.0
    return s

def damage_mask():
    """fixed damaged subset, identical across cells and bodies."""
    rng = np.random.RandomState(555)
    m = np.zeros(N, dtype=bool); m[rng.choice(N, int(DAMAGE_FRAC * N), replace=False)] = True
    return m

DMASK = damage_mask()

def unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)

def side_of(eng, P):
    PP = np.r_[P, -P]
    with torch.no_grad():
        idx = (eng.u_t.double() @ torch.tensor(PP, dtype=torch.float64, device=DEV).T).argmax(1)
    idx = idx.cpu().numpy()
    q = (idx < len(P)).astype(np.int8)
    near = idx % len(P)
    return q, near

def run_dev(P_init, seed, signs, damaged, sigma):
    eng = SignEngine(N=N, device=DEV, steps=STEPS, manifold="s3",
                     topology="random", fatigue_type="gradual")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
    g = np.ones(N)
    P = P_init.copy()
    use = np.zeros(len(P)); frozen = np.zeros(len(P), dtype=bool)
    farrun = 0
    accs = []
    for t in range(1, STEPS + 1):
        Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
        eng.prefs = Pt; eng.n_sub = Pt.shape[0]
        if eng.fatigue is None or eng.fatigue.shape[1] != Pt.shape[0]:
            eng.fatigue = torch.zeros(eng.N, Pt.shape[0], device=DEV)
        q, near = side_of(eng, P)
        qn = np.where(rng.rand(N) < EPS, 1 - q, q) if EPS > 0 else q
        e = BETA * e + (2.0 * qn - 1.0)
        flip = e < -THETA
        if flip.any():
            c = c.copy(); c[flip] *= -1.0; e = e.copy(); e[flip] = 0.0
        if damaged and t == DAMAGE_STEP:
            g = g.copy(); g[DMASK] = DAMAGE_GAIN
        eff = c * signs * g
        eng.agent_sign = torch.tensor(eff, dtype=torch.float32, device=DEV)
        eng.step()
        q2, near2 = side_of(eng, P)
        dist = 1.0 - np.abs(eng.u_t.double().cpu().numpy() @ P.T)
        far = (dist.min(1) > DMIN)
        for j in range(len(P)):
            m = (q2 == 1) & (near2 == j)
            if m.any() and not frozen[j]:
                cen = eng.u_t.double()[torch.tensor(m, dtype=torch.bool,
                          device=DEV)].mean(0).cpu().numpy()
                P[j] = (1 - ETA) * P[j] + ETA * cen
                P[j] /= np.linalg.norm(P[j]) + 1e-12
                use[j] += int(m.sum())
                if use[j] > sigma: frozen[j] = True
        farrun = farrun + 1 if far.sum() >= K else 0
        if farrun == W and len(P) < CAP:
            cen = eng.u_t.double()[torch.tensor(far, device=DEV)].mean(0).cpu().numpy()
            cen /= np.linalg.norm(cen) + 1e-12
            P = np.r_[P, cen[None, :]]
            use = np.r_[use, [0.0]]; frozen = np.r_[frozen, [False]]
            farrun = 0
        if t >= FIRST:
            accs.append(float((c * signs > 0).mean()))
    return P, c, float(accs[-1])

def probe_pair(P, c, signs, seed, steps=1500):
    eng = SignEngine(N=N, device=DEV, steps=steps, manifold="s3",
                     topology="random", fatigue_type="gradual")
    Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
    eng.prefs = Pt; eng.n_sub = Pt.shape[0]
    eng.fatigue = torch.zeros(N, Pt.shape[0], device=DEV)
    torch.manual_seed(seed)
    eng.agent_sign = torch.tensor(c * signs, dtype=torch.float32, device=DEV)
    PPt = torch.tensor(np.r_[P, -P], dtype=torch.float64, device=DEV)
    Ms, gs = [], []
    for t in range(1, steps + 1):
        eng.step()
        if t >= 300:
            u = eng.u_t.double(); Ms.append(u.mean(0).norm().item())
            idx = (u @ PPt.T).argmax(1)
            gs.append(((idx < len(P)).double().mean().item()
                       - (idx >= len(P)).double().mean().item()))
    m, g_ = float(np.mean(Ms)), float(np.mean(gs))
    return m, g_, m * max(0.0, g_)

def disp_matched(PA, PB):
    D = 1.0 - np.abs(PA @ PB.T)
    return float(D.min(1).mean())

res = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    PA, cA, accA = run_dev(P0, SEED, s, damaged=False, sigma=SIGMA_PLASTIC)
    PB, cB, accB = run_dev(P0, SEED, s, damaged=True, sigma=SIGMA_PLASTIC)
    PAr, PBr = unit(PA), unit(PB)
    r = {"acc_A": accA, "acc_B": accB,
         "nodesA": len(PAr), "nodesB": len(PBr),
         "disp": disp_matched(PAr, PBr)}
    r["T0_A_own"] = probe_pair(PAr, cA, s, PROBE_SEED)[2]
    r["T0_B_own"] = probe_pair(PBr, cB, s, PROBE_SEED)[2]
    r["T2_devbearer_freshsub"] = probe_pair(unit(P0), cA, s, PROBE_SEED)[2]
    r["T4_Abearer_Bsub"] = probe_pair(PBr, cA, s, PROBE_SEED)[2]
    r["cross_pen"] = abs(r["T0_A_own"] - r["T4_Abearer_Bsub"])
    PF1, _, aF1 = run_dev(P0, SEED, s, damaged=False, sigma=SIGMA_FROZEN)
    PF2, _, aF2 = run_dev(P0, SEED, s, damaged=True, sigma=SIGMA_FROZEN)
    r["disp_frozen_ctrl"] = disp_matched(unit(PF1), unit(PF2))
    res[bs] = r
    print(f"body {bs}: accA {accA:.3f} accB {accB:.3f} disp {r['disp']:.4f} "
          f"(frozen ctrl {r['disp_frozen_ctrl']:.4f}) "
          f"T0A {r['T0_A_own']:.3f} T0B {r['T0_B_own']:.3f} "
          f"T2 {r['T2_devbearer_freshsub']:.3f} T4 {r['T4_Abearer_Bsub']:.3f} "
          f"cross_pen {r['cross_pen']:.4f}", flush=True)

p1 = sum(1 for bs in BODY_SEEDS
         if res[bs]["disp"] > 0.05 and res[bs]["acc_A"] > 0.95 and res[bs]["acc_B"] > 0.95)
p2 = sum(1 for bs in BODY_SEEDS if res[bs]["cross_pen"] >= 0.05)
p3 = sum(1 for bs in BODY_SEEDS if res[bs]["T2_devbearer_freshsub"] > 0.55)
print(f"P1 SUBSTRATE-MEMORY (disp>0.05, accs>0.95): {p1}/3 (need >=2/3)")
print(f"P2 SUBSTRATE-SPECIFIC HOSTING (cross_pen>=0.05): {p2}/3 (need >=2/3)")
print(f"P3 bearer-locality control (T2 fit>0.55): {p3}/3 (predicted 3/3)")
if p1 >= 2 and p2 >= 2:
    verdict = "D3_PERMANENT_FATIGUE POSITIVE"
elif p1 == 0:
    verdict = "D3_PERMANENT_FATIGUE NULL-convergence"
else:
    verdict = "D3_PERMANENT_FATIGUE MIXED"
print(verdict)
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
          "d3_fatigue.json"), "w"), indent=1, default=list)
