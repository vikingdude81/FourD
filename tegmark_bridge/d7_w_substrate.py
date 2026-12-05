"""D7 -- CAN THE BEARER BE CONSTITUTED BY THE EDGE-WEIGHT SUBSTRATE?
Pre-registration (committed before scoring; run date logged separately).

Motivation (D6a, §5.53): permanent Hebbian edge-weight co-activation on
FIXED geometry stores developmental history durably (dW 0.080-0.083 vs
seed-noise 0.020-0.024, 3/3 bodies), but attached POST-HOC the record is
functionally inert to the bearer (fit gap 0.0013-0.0018). D6a's W never
influenced development. D7 closes the loop: W_t co-evolves with
development AND steers it online -- prefs fed to the engine each step are
strength-weighted by the CURRENT W row (KAPPA=1.0, scale in [1,2]).
Question: does the closed loop make the edge record bearer-relevant --
i.e. does history written into W change the final ENACTED bearer record
c and its fit, beyond seed noise?

Apparatus: identical to D6a -- 600-cell P0 19 nodes fixed by construction
(no drift, no node addition), 4-NN chord graph (k=4), edge memory
W[i,j] += co_i*co_j/N^2 no decay, bearer rule BETA=0.9 THETA=7 EPS=0.15
with adapt=True, fatigue preserved (resized only on node-count change;
count is constant here), lesion B = flip 20% of eff on [500,1500),
SEED 9201, bodies 9401-9403, probe seed 9202.
Arms per body:
  A clean steer=True | B lesion steer=True | C clean seed-9205 steer=True
  (same-history noise control) | D clean steer=False | E lesion steer=False
  (D6a replicas, attribution control for the steering loop).
Liveliness instrumented in-run: mean ||prefs_t - P0||_F / ||P0||_F over
steered steps; gate G0 > 0.05, else NULL-intervention (no verdict).
Also reported: fit(A) vs fit(D) contrast = functional effect of the loop.

Gates (fixed pre-run):
  Carrier prerequisite (as D6a E1): dW(A,B) > 0.05 and dW(A,B) > 2*dW(A,C).
  G2a RECORD INDIVIDUATION: hamming(c_A,c_B) > 0.02 and
      > 2*hamming(c_A,c_C).
  G2b FUNCTIONAL INDIVIDUATION: |fit(c_A;W_A) - fit(c_A;W_B)| > 0.02 and
      > 2*|fit(c_A;W_A) - fit(c_A;W_C)|, fit via probe_pair with
      strength-weighted prefs (D6a readout form, kappa=2).
  VERDICT D7_BEARER_CONSTITUTED POSITIVE iff carrier prerequisite AND
  (G2a or G2b) hold for >= 2/3 bodies; else D7_NULL (record survives
  closed-loop development but does not constitute the bearer).
Predictions: P1 dW under steering >= dW without (loop at least preserves
the carrier); P2 if the D6a bearer-inertness is loop-robust, G2a/G2b
fail; if W is identity-bearing the closed loop is the route that makes it
so. Secondary (not gated): hamming(c_A,c_D) = how much the loop itself
moves the bearer record.

Smoke hooks (pre-registered): D7_STEPS / D7_FIRST env overrides, defaults
6000/1000; smoke runs are plumbing checks only, never scored.
Replication: local (5090) + x99; criterion = identical verdicts, fits/dW
within +/-0.02 (torch GPU architectures differ).
Outputs: tegmark_bridge/outputs/d7_w_substrate.json.
"""
import sys, os, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
import torch
from universality_test import UniversalEngine
from graphs import six00_cell

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
if os.environ.get("FORCE_CPU") == "1":
    DEV = "cpu"
N, STEPS, FIRST = 128, int(os.environ.get("D7_STEPS", 6000)), int(os.environ.get("D7_FIRST", 1000))
PROBE = 150
BETA, THETA, EPS = 0.9, 7.0, 0.15
KAPPA = 1.0
SIGMA_FROZEN = 1500

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d7step>", "exec"), _ns)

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
SEED = 9201; PROBE_SEED = 9202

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

def knn_edges(P, k=4):
    S = P @ P.T
    np.fill_diagonal(S, -9.0)
    E = np.zeros((len(P), len(P)), dtype=bool)
    for i in range(len(P)):
        nb = np.argsort(-S[i])[:k]
        for j in nb:
            E[i, j] = True; E[j, i] = True
    return E

def new_engine(steps):
    return SignEngine(N=N, device=DEV, steps=steps, manifold="s3",
                      topology="random", fatigue_type="gradual")

def probe_pair(P, c, signs, seed, steps=1500):
    eng = new_engine(steps)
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

def wpref(W):
    n = W.sum(1); n = n / (n.max() + 1e-12)
    return P0 * (1.0 + 2.0 * n)[:, None]

def dW_norm(WA, WB):
    return float(np.linalg.norm(WA - WB) / np.sqrt(np.linalg.norm(WA) ** 2 + np.linalg.norm(WB) ** 2 + 1e-12))

def run_w_loop(P_init, seed, signs, lesion=False, steer=True, steps=STEPS):
    """D6a regime (fixed geometry, no addition) + optional closed loop:
    prefs_t = P0 * (1 + KAPPA * Wrow_norm_t) fed to the engine each step."""
    eng = new_engine(steps)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
    P = P_init.copy()
    Wmat = np.zeros((len(P), len(P)))
    liv = []
    for t in range(1, steps + 1):
        if steer:
            nrm = Wmat.sum(1); nrm = nrm / (nrm.max() + 1e-12)
            Pt = P0 * (1.0 + KAPPA * nrm)[:, None]
        else:
            Pt = P0
        if eng.fatigue is None or eng.fatigue.shape[1] != Pt.shape[0]:
            eng.fatigue = torch.zeros(eng.N, Pt.shape[0], device=DEV)
        eng.prefs = torch.tensor(Pt, dtype=torch.float32, device=DEV)
        eng.n_sub = Pt.shape[0]
        if steer:
            liv.append(float(np.linalg.norm(Pt - P0) / np.linalg.norm(P0)))
        q, near = side_of(eng, P)
        qn = np.where(rng.rand(N) < EPS, 1 - q, q) if EPS > 0 else q
        e = BETA * e + (2.0 * qn - 1.0)
        flip = e < -THETA
        if flip.any():
            c = c.copy(); c[flip] *= -1.0; e = e.copy(); e[flip] = 0.0
        eff = c * signs
        if lesion and 500 <= t < 1500:
            mask = rng.rand(N) < 0.20
            eff = np.where(mask, -eff, eff)
        eng.agent_sign = torch.tensor(eff, dtype=torch.float32, device=DEV)
        eng.step()
        q2, near2 = side_of(eng, P)
        co = np.zeros(len(P))
        for j in range(len(P)):
            co[j] = int(((q2 == 1) & (near2 == j)).sum())
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                if EDG[i, j]:
                    inc = co[i] * co[j] / (N * N)
                    Wmat[i, j] += inc; Wmat[j, i] += inc
        if t >= FIRST:
            pass  # accs computed at end from c; probe metrics via probe_pair
    acc = None
    return P, c, float((c * signs > 0).mean()), (float(np.mean(liv)) if liv else 0.0), Wmat

EDG = knn_edges(unit(P0), k=4)

res = {"apparatus": {"N": N, "STEPS": STEPS, "FIRST": FIRST, "KAPPA": KAPPA,
                     "bodies": list(BODY_SEEDS), "seed": SEED,
                     "edges": int(EDG.sum() // 2)}, "d7": {}}
print(f"== D7 closed-loop edge substrate == edges {int(EDG.sum()//2)} "
      f"KAPPA {KAPPA} STEPS {STEPS}", flush=True)
liv_all = []
for bs in BODY_SEEDS:
    s = body_signs(bs)
    _, cA, accA, livA, WA = run_w_loop(P0, SEED, s, lesion=False, steer=True)
    _, cB, accB, _, WB = run_w_loop(P0, SEED, s, lesion=True, steer=True)
    _, cC, accC, _, WC = run_w_loop(P0, 9205, s, lesion=False, steer=True)
    _, cD, accD, _, WD = run_w_loop(P0, SEED, s, lesion=False, steer=False)
    _, cE, accE, _, WE = run_w_loop(P0, SEED, s, lesion=True, steer=False)
    liv_all.append(livA)
    dW = dW_norm(WA, WB); dWc = dW_norm(WA, WC)
    dW_ns = dW_norm(WD, WE)
    carrier = dW > 0.05 and dW > 2.0 * dWc
    hAB = float((cA != cB).mean()); hAC = float((cA != cC).mean())
    g2a = hAB > 0.02 and hAB > 2.0 * hAC
    fit_own = probe_pair(wpref(WA), cA, s, PROBE_SEED)[2]
    fit_cross = probe_pair(wpref(WB), cA, s, PROBE_SEED)[2]
    fit_ctrl = probe_pair(wpref(WC), cA, s, PROBE_SEED)[2]
    fit_plain = probe_pair(unit(P0), cA, s, PROBE_SEED)[2]
    eg = abs(fit_own - fit_cross); ec = abs(fit_own - fit_ctrl)
    g2b = eg > 0.02 and eg > 2.0 * ec
    hAD = float((cA != cD).mean())
    fitD = probe_pair(wpref(WD), cA, s, PROBE_SEED)[2]
    res["d7"][str(bs)] = {"liv": livA, "dW": dW, "dW_ctrl": dWc, "dW_nosteer": dW_ns,
                          "carrier_ok": carrier, "hAB": hAB, "hAC": hAC, "g2a": g2a,
                          "fit_ownW": fit_own, "fit_crossW": fit_cross,
                          "fit_ctrlW": fit_ctrl, "fit_plain": fit_plain,
                          "fitgap": eg, "ctrlgap": ec, "g2b": g2b,
                          "hAD": hAD, "fitD_ownW": fitD,
                          "accA": accA, "accB": accB}
    print(f"body {bs}: liv {livA:.4f} dW {dW:.4f} ctrl {dWc:.4f} nosteer {dW_ns:.4f} "
          f"carrier {'OK' if carrier else 'NO'} | hamAB {hAB:.4f} hamAC {hAC:.4f} "
          f"G2a {'PASS' if g2a else 'FAIL'} | fit ownW {fit_own:.3f} crossW {fit_cross:.3f} "
          f"ctrlW {fit_ctrl:.3f} gap {eg:.4f} ctrlgap {ec:.4f} G2b {'PASS' if g2b else 'FAIL'} "
          f"| loop-vs-nosteer ham(cA,cD) {hAD:.4f}", flush=True)

mean_liv = float(np.mean(liv_all))
if mean_liv <= 0.05:
    res["d7"]["verdict"] = f"NULL-intervention (liveliness {mean_liv:.4f} <= 0.05)"
    print(f"G0 liv {mean_liv:.4f} -> {res['d7']['verdict']}", flush=True)
else:
    ng = sum(1 for bs in BODY_SEEDS
             if res["d7"][str(bs)]["carrier_ok"]
             and (res["d7"][str(bs)]["g2a"] or res["d7"][str(bs)]["g2b"]))
    res["d7"]["verdict"] = ("D7_BEARER_CONSTITUTED POSITIVE" if ng >= 2 else
                            "D7_NULL (edge record survives closed-loop development "
                            "but does not constitute the bearer)")
    print(f"G0 liv {mean_liv:.4f} live | carriers+G2 {ng}/3 -> {res['d7']['verdict']}", flush=True)

json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
          "d7_w_substrate.json"), "w"), indent=1, default=list)
print("ALL_EXIT", flush=True)
