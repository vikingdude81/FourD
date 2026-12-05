"""D9 -- CARRIER CERTIFICATION UNDER FULL LAPLACIAN COUPLING (strengthened history-write, softened synchronizer)
Pre-registration (committed before scoring; run date logged separately).

D9 delta from D8 (the only two changes; gates/verdict apparatus identical):
(1) LESION strengthened to 35% eff-flip on [400,1900) -- stronger, longer
    history-write channel (D8 lesion 20% [500,1500));
(2) LAM lowered 0.5 -> 0.35 -- D8 §5.56 showed full coupling compresses
    both separation and seed-noise (synchronizer); lowering gain reduces
    contraction of the activity differences that write W.
Purpose: certify the P1 carrier gate (dW(A,B) > 0.05 AND > 2x seed-noise)
at the full-matrix interface so the bearer-side gates (G2a/G2b/S1) can be
SCORED rather than descriptive. If P1 fails again, the full-coupling
route is CLOSED with two pre-registered near-misses and no bearer verdict;
the interface line then requires a new intervention class, not tuning.

Motivation (D7 §5.54 + §5.55 audit): the closed loop stored and amplified
history (P1 PASS) but the bearer record stayed identical (hamming 0.0000).
§5.55 correction #1: D7's readout collapsed W to row sums
(nrm = Wmat.sum(1)) -- a DIAGONAL (degree) interface that discards
relational structure. ChatGPT audit proposal (packet review 2026-12-05):
let the FULL connectivity participate in state evolution via the graph
Laplacian L(W) = diag(W.1) - W. D8 = interface-preserving coupling:
identical D7 development (fixed 600-cell 19-node geometry, 4-NN chord
graph, permanent Hebbian edge memory, bearer rule BETA=0.9 THETA=7
EPS=0.15, SEED 9201, bodies 9401-9403, probe seed 9202) but the online
steering feeds prefs through the full matrix:
    Pt = rownorm(P0 - LAM * Lhat(W_t) @ P0),  Lhat = L/max(deg), LAM=0.5
(N.B. u_t is 128-subject indexed, NOT 19-node indexed; the interface
that W can act on matrix-wise is the 19-node prefs matrix -- D7's
row-sum readout was the diagonal special case of this action.)

Arms per body:
  A clean lap-loop | B lesion (flip 20% eff on [500,1500)) lap-loop
  C clean seed-9205 lap-loop (same-history noise control)
  D loop OFF (D6a replica; attribution for the loop itself)
  W'_B = degree-preserving edge-rewiring of W_B (RNG 777, weighted
  2-swaps, row sums preserved to 1e-10, dW(W_B,W'_B) > 0.15):
  relational SPECIFICITY control used in probes only.
  Probes (probe_pair steps=1500, PROBE_SEED 9202), fit(c_A; W) with
  interface form: full-lap (LAM=0.5) for W in {W_A, W_B, W_C, W'_B};
  plus D7-form strength-weighted prefs (kappa=2) as diagnostic.

Gates (fixed pre-run):
  G0 LIVELINESS: mean ||Pt-P0||_F/||P0||_F over steered steps >= FIRST
     > 0.05 for all 3 lap-loop arms; else NULL-intervention, no verdict.
  P1 CARRIER: dW(A,B) > 0.05 and dW(A,B) > 2*dW(A,C).
  G2a RECORD INDIVIDUATION: hamming(c_A,c_B) > 0.02 and
      > 2*hamming(c_A,c_C).
  G2b RELATIONAL FUNCTIONAL INDIVIDUATION (full-interface fit):
      |fit(c_A;W_A) - fit(c_A;W_B)| > 0.02 and
      > 2*|fit(c_A;W_A) - fit(c_A;W_C)|.
  S1 RELATIONAL SPECIFICITY: rewiring at fixed degrees must disrupt the
      functional signature: |fit(c_A;W_B) - fit(c_A;W'_B)| > 0.02.
      (If instead fit(c_A;W'_B) ~= fit(c_A;W_B), the effect was carried
      by degrees, not connectivity.)
  VERDICT D9_RELATIONAL_POSITIVE iff P1 and (G2a or G2b) and S1 all hold
  for >= 2/3 bodies. If P1 holds but G2a and G2b fail for >= 2/3:
  D8_NULL (bearer-inertness is interface-robust -- the strongest possible
  bearer-side closure). If G2 holds for >= 2/3 but S1 fails for >= 2/3:
  D9_DEGREE_MEDIATED (full interface adds nothing over D7's row sums).
Predictions: P1 carrier survives full-matrix coupling (dW >= D7 levels
0.057-0.060). P2 (dissociation test): if §5.54's bearer-inertness is
robust to interface form, G2a/G2b FAIL despite full coupling and
liveliness >= 0.05; if relational identity is physically realizable,
this interface is where it must appear (fit gap up while D7-form gap
stays ~noise). Secondary (not gated): hamming(c_A,c_D) = how much the
lap-loop itself moves the record; dW(A,B) under lap coupling vs D7.

Smoke hooks (pre-registered): D9_STEPS / D9_FIRST env overrides,
defaults 6000/1000; smoke runs are plumbing checks only, never scored.
Replication: local (5090) + x99; criterion = identical verdicts and
per-cell agreement within +/-0.02 on fits/dW/hamming.
Outputs: tegmark_bridge/outputs/d9_history_certify.json.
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
N, STEPS, FIRST = 128, int(os.environ.get("D9_STEPS", 6000)), int(os.environ.get("D9_FIRST", 1000))
BETA, THETA, EPS = 0.9, 7.0, 0.15
LAM = 0.35

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d9step>", "exec"), _ns)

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

def lap_hat(W):
    deg = W.sum(1)
    return (np.diag(deg) - W) / (deg.max() + 1e-12)

def lap_prefs(W, lam=LAM):
    Pt = P0 - lam * (lap_hat(W) @ P0)
    return unit(Pt)

def wpref(W):  # D7/D6a diagonal form, diagnostic only
    n = W.sum(1); n = n / (n.max() + 1e-12)
    return P0 * (1.0 + 2.0 * n)[:, None]

def probe_fit(Pt, c, signs, seed, steps=None):
    steps = steps or int(os.environ.get("D9_PROBE_STEPS", 1500))
    eng = new_engine(steps)
    Pt_t = torch.tensor(Pt, dtype=torch.float32, device=DEV)
    eng.prefs = Pt_t; eng.n_sub = Pt_t.shape[0]
    eng.fatigue = torch.zeros(N, Pt_t.shape[0], device=DEV)
    torch.manual_seed(seed)
    eng.agent_sign = torch.tensor(c * signs, dtype=torch.float32, device=DEV)
    PPt = torch.tensor(np.r_[Pt, -Pt], dtype=torch.float64, device=DEV)
    Ms, gs = [], []
    for t in range(1, steps + 1):
        eng.step()
        if t >= 300:
            u = eng.u_t.double(); Ms.append(u.mean(0).norm().item())
            idx = (u @ PPt.T).argmax(1)
            gs.append(((idx < len(Pt)).double().mean().item()
                       - (idx >= len(Pt)).double().mean().item()))
    m, g = (float(np.mean(Ms)) if Ms else 0.0), (float(np.mean(gs)) if gs else 0.0)
    return m * max(0.0, g)

def dW_norm(WA, WB):
    return float(np.linalg.norm(WA - WB) / np.sqrt(np.linalg.norm(WA) ** 2 + np.linalg.norm(WB) ** 2 + 1e-12))

def rewire_degree_matched(W, rng_seed=777, target_dW=0.15):
    """Weighted 2-swaps preserving weighted degrees exactly; returns W'."""
    Wp = W.copy()
    rng = np.random.RandomState(rng_seed)
    nz = [(i, j) for i in range(len(W)) for j in range(i + 1, len(W)) if Wp[i, j] > 1e-12]
    for _ in range(400):
        if dW_norm(W, Wp) > target_dW:
            break
        nz = [(i, j) for i in range(len(Wp)) for j in range(i + 1, len(Wp)) if Wp[i, j] > 1e-12]
        if len(nz) < 2: break
        a, b = rng.choice(len(nz), 2, replace=False)
        (i, j), (k, l) = nz[a], nz[b]
        if len({i, j, k, l}) < 4: continue
        if Wp[i, k] > 0 or Wp[j, l] > 0: continue
        d = min(Wp[i, j], Wp[k, l])
        Wp[i, j] -= d; Wp[j, i] -= d; Wp[k, l] -= d; Wp[l, k] -= d
        Wp[i, k] += d; Wp[k, i] += d; Wp[j, l] += d; Wp[l, j] += d
    assert np.abs(Wp.sum(1) - W.sum(1)).max() < 1e-10, "degree not preserved"
    return Wp

def run_lap_loop(P_init, seed, signs, lesion=False, steer=True, steps=STEPS):
    """D7 regime, but steering applies the FULL Laplacian of W_t to prefs."""
    eng = new_engine(steps)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
    P = P_init.copy()
    Wmat = np.zeros((len(P), len(P)))
    liv = []
    for t in range(1, steps + 1):
        if steer:
            Pt = lap_prefs(Wmat)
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
        if lesion and 400 <= t < 1900:
            mask = rng.rand(N) < 0.35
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
    acc = float((c * signs > 0).mean())
    return P, c, acc, (float(np.mean(liv)) if liv else 0.0), Wmat

EDG = knn_edges(unit(P0), k=4)

res = {"apparatus": {"N": N, "STEPS": STEPS, "FIRST": FIRST, "LAM": LAM,
                     "bodies": list(BODY_SEEDS), "seed": SEED,
                     "edges": int(EDG.sum() // 2)}, "d9": {}}
print(f"== D9 carrier-certify (LAM 0.35, lesion 35% [400,1900)) == edges {int(EDG.sum()//2)} "
      f"LAM {LAM} STEPS {STEPS}", flush=True)
g0 = []
for bs in BODY_SEEDS:
    s = body_signs(bs)
    _, cA, accA, livA, WA = run_lap_loop(P0, SEED, s, lesion=False, steer=True)
    _, cB, accB, _, WB = run_lap_loop(P0, SEED, s, lesion=True, steer=True)
    _, cC, accC, _, WC = run_lap_loop(P0, 9205, s, lesion=False, steer=True)
    _, cD, accD, _, WD = run_lap_loop(P0, SEED, s, lesion=False, steer=False)
    g0.append(livA)
    def ham(x, y): return float((x != y).mean())
    dW = dW_norm(WA, WB); dWc = dW_norm(WA, WC)
    WBp = rewire_degree_matched(WB)
    dW_rew = dW_norm(WB, WBp)
    # full-interface cross-evaluation probes
    f_AA = probe_fit(lap_prefs(WA), cA, s, PROBE_SEED)
    f_AB = probe_fit(lap_prefs(WB), cA, s, PROBE_SEED)
    f_AC = probe_fit(lap_prefs(WC), cA, s, PROBE_SEED)
    f_AW = probe_fit(lap_prefs(WBp), cA, s, PROBE_SEED)
    # D7 diagonal-form diagnostic
    d_AA = probe_fit(wpref(WA), cA, s, PROBE_SEED)
    d_AB = probe_fit(wpref(WB), cA, s, PROBE_SEED)
    d_AC = probe_fit(wpref(WC), cA, s, PROBE_SEED)
    g_ab_lap = abs(f_AA - f_AB); g_ac_lap = abs(f_AA - f_AC)
    g_rew = abs(f_AB - f_AW)
    g_ab_diag = abs(d_AA - d_AB); g_ac_diag = abs(d_AA - d_AC)
    p1 = dW > 0.05 and dW > 2.0 * dWc
    g2a = ham(cA, cB) > 0.02 and ham(cA, cB) > 2 * ham(cA, cC)
    g2b = g_ab_lap > 0.02 and g_ab_lap > 2 * g_ac_lap
    s1 = g_rew > 0.02
    res["d9"][bs] = {"accA": accA, "accB": accB, "accC": accC, "accD": accD,
                     "liv": livA, "dW": dW, "dW_ctrl": dWc, "dW_rew": dW_rew,
                     "ham_AB": ham(cA, cB), "ham_AC": ham(cA, cC),
                     "ham_AD": ham(cA, cD),
                     "fit_AA": f_AA, "fit_AB": f_AB, "fit_AC": f_AC, "fit_AW": f_AW,
                     "diag_AA": d_AA, "diag_AB": d_AB, "diag_AC": d_AC,
                     "g_ab_lap": g_ab_lap, "g_ac_lap": g_ac_lap, "g_rew": g_rew,
                     "g_ab_diag": g_ab_diag, "g_ac_diag": g_ac_diag,
                     "P1": p1, "G2a": g2a, "G2b": g2b, "S1": s1}
    print(f"body {bs}: liv {livA:.4f} dW {dW:.4f} ctrl {dWc:.4f} rew {dW_rew:.4f} | "
          f"hamAB {ham(cA,cB):.4f} hamAC {ham(cA,cC):.4f} hamAD {ham(cA,cD):.4f} | "
          f"lap fit AA {f_AA:.4f} AB {f_AB:.4f} AC {f_AC:.4f} AW {f_AW:.4f} | "
          f"diag AA {d_AA:.4f} AB {d_AB:.4f} | P1 {p1} G2a {g2a} G2b {g2b} S1 {s1}", flush=True)

g0_ok = all(x > 0.05 for x in g0)
n1 = sum(1 for bs in BODY_SEEDS if res["d9"][bs]["P1"])
n2a = sum(1 for bs in BODY_SEEDS if res["d9"][bs]["G2a"])
n2b = sum(1 for bs in BODY_SEEDS if res["d9"][bs]["G2b"])
ns1 = sum(1 for bs in BODY_SEEDS if res["d9"][bs]["S1"])
if not g0_ok:
    verdict = "D9_NULL-INTERVENTION (liveliness gate failed, no verdict)"
elif n1 < 2:
    verdict = "D9_NULL-INTERVENTION (carrier failed under full coupling, no verdict)"
elif n2a >= 2 or n2b >= 2:
    verdict = ("D9_RELATIONAL_POSITIVE" if ns1 >= 2 else
               "D9_DEGREE_MEDIATED (G2 held but degree-preserving rewiring did not disrupt)")
else:
    verdict = "D9_NULL (bearer-inertness robust to full-matrix interface)"
res["gates"] = {"G0": g0_ok, "P1": n1, "G2a": n2a, "G2b": n2b, "S1": ns1}
res["verdict"] = verdict
print(f"G0 {g0_ok} P1 {n1}/3 G2a {n2a}/3 G2b {n2b}/3 S1 {ns1}/3 -> {verdict}", flush=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "d9_history_certify.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("WROTE", out, flush=True)
