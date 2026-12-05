"""D4: ordered spectral gating on the developing substrate (D-series).

Background: on a FIXED substrate, spectral gating is a fixed linear
filter (Lc+I)^-1 applied to activations; gates at different times
compose to the same operator product up to intervening linear dynamics,
so gate ORDER cannot matter. On the D2 DEVELOPING substrate each gate
reshapes the agent cloud, which reshapes use-driven drift, which
reshapes the substrate that later gates act on. Order-dependence is
therefore only physically possible on an adaptive substrate -- D4 tests
exactly this.

D4 pre-registration (this file, committed before any run):
Harness = D2 exactly (SignEngine patched step, 600-cell P0 selection,
use-drift ETA=0.002, far-field addition K=16/DMIN=0.45/W=250, cap 24,
bearer = D1 rule theta=7 beta=0.9 eps=0.15 with per-slot flip as in D2).

GATE: during a gate window, the bearer drive eff is spectrally gated:
eff_g = (Lc + I)^-1 @ eff, where Lc is the Laplacian of the
nearest-preference graph (agent -> argmin chord node) recomputed each
step. Same construction family as E12 gate_step.

ARMS (same body signs, same engine SEED=9201):
  Plastic regime (SIGMA=inf, never freezes -- D2b, max history exposure):
    N   none               : no gating
    A   early400_late1000  : gate windows [600,1000) and [2400,3400)
    B   early1000_late400  : gate windows [600,1600) and [3000,3400)
  A and B apply the SAME total gating budget (800 + 600 = 1400 steps)
  with the slot sizes swapped in time: early-heavy vs late-heavy.
  Frozen control regime (SIGMA=1500, freezes ~step 220 before any
  window, per D2 finding): arms A and B only.

GATES (pre-registered):
  P1 ORDER-ON-PLASTIC: |fitA - fitB| >= 0.02 for >= 2/3 bodies, where
     fit = probe_pair(unit(P_final), c_final, signs, seed 9202)[2].
  P3 FROZEN CONTROL: |fitA - fitB| <= 0.01 for all 3 bodies (a frozen
     substrate cannot encode gate order).
  P1 PASS + P3 PASS => the developing substrate carries ORDER-dependent
     history although the bearer rule and total gating budget are
     identical across arms: ordered spectral gating is a substrate-side
     memory channel distinct from bearer-path history (which D2/D2b
     showed is NOT carried).
  P1 FAIL + P3 PASS => even the plastic substrate washes out gate order;
     convergence dominates; strengthens the D2 bearer-local conclusion
     (logged as NULL-convergence).
  Mechanism readout (not a gate): disp_matched(P_A, P_B) in the plastic
  regime -- how much the node sets themselves diverge by order.
Bodies 9401/9402/9403; engine seed 9201; probes seed 9202.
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

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d4step>", "exec"), _ns)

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

ARMS = [
    ("none", []),
    ("early400_late1000", [(600, 1000), (2400, 3400)]),
    ("early1000_late400", [(600, 1600), (3000, 3400)]),
]

def body_signs(bs):
    rng = np.random.RandomState(bs)
    s = np.ones(N); s[rng.choice(N, N // 2, replace=False)] = -1.0
    return s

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

def gate_matrix(near):
    A = np.zeros((N, N))
    A[np.arange(N), near] = 1.0
    Lc = np.diag(A.sum(1)) - A
    return np.linalg.inv(Lc + np.eye(N))

def run_gate(P_init, seed, signs, gates, sigma):
    eng = SignEngine(N=N, device=DEV, steps=STEPS, manifold="s3",
                     topology="random", fatigue_type="gradual")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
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
        eff = c * signs
        if any(a0 <= t < a1 for a0, a1 in gates):
            eff = gate_matrix(near) @ eff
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
    m, g = float(np.mean(Ms)), float(np.mean(gs))
    return m, g, m * max(0.0, g)

def disp_matched(PA, PB):
    D = 1.0 - np.abs(PA @ PB.T)
    return float(D.min(1).mean())

res = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    r = {}
    finals = {}
    for name, gates in ARMS:
        P, c, acc = run_gate(P0, SEED, s, gates, SIGMA_PLASTIC)
        fit = probe_pair(unit(P), c, s, PROBE_SEED)[2]
        finals[name] = (P, c, fit)
        r[f"plast_{name}"] = {"acc": acc, "fit": fit, "nodes": len(P)}
        print(f"body {bs} plastic {name:18s} acc {acc:.3f} fit {fit:.3f} nodes {len(P)}", flush=True)
    d_order = abs(finals["early400_late1000"][2] - finals["early1000_late400"][2])
    d_disp = disp_matched(unit(finals["early400_late1000"][0]),
                          unit(finals["early1000_late400"][0]))
    r["plast_d_fit"] = d_order
    r["plast_d_disp"] = d_disp
    for name, gates in ARMS[1:]:
        P2, c2, acc2 = run_gate(P0, SEED, s, gates, SIGMA_FROZEN)
        fit2 = probe_pair(unit(P2), c2, s, PROBE_SEED)[2]
        r[f"frz_{name}"] = {"acc": acc2, "fit": fit2, "nodes": len(P2)}
        print(f"body {bs} frozen  {name:18s} acc {acc2:.3f} fit {fit2:.3f} nodes {len(P2)}", flush=True)
    d_frz = abs(r["frz_early400_late1000"]["fit"] - r["frz_early1000_late400"]["fit"])
    r["frz_d_fit"] = d_frz
    res[bs] = r
    print(f"body {bs}: Δfit plastic {d_order:.4f} disp {d_disp:.4f} | frozen Δfit {d_frz:.4f}", flush=True)

p1 = sum(1 for bs in BODY_SEEDS if res[bs]["plast_d_fit"] >= 0.02)
p3 = sum(1 for bs in BODY_SEEDS if res[bs]["frz_d_fit"] <= 0.01)
print(f"P1 ORDER-ON-PLASTIC: {p1}/3 bodies (Δfit>=0.02; need >=2/3)")
print(f"P3 FROZEN CONTROL: {p3}/3 bodies (Δfit<=0.01; need 3/3)")
if p1 >= 2 and p3 == 3:
    verdict = "D4_ORDERED_GATING POSITIVE"
elif p1 == 0 and p3 == 3:
    verdict = "D4_ORDERED_GATING NULL-convergence"
else:
    verdict = "D4_ORDERED_GATING MIXED"
print(verdict)
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
          "d4_ordered.json"), "w"), indent=1, default=list)
