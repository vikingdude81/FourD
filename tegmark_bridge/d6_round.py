"""D6 round: the four open substrate routes from the 2026-12-05 share audit.

One module, four pre-registered experiments, shared D-series harness
(D2/D4 anatomy: SignEngine source-surgery step, 600-cell P0 19-node pick,
bearer D1 rule BETA=0.9 THETA=7 EPS=0.15, engine SEED=9201, probes 9202,
bodies 9401-9403, noise floor notes as in D2). Committed BEFORE scoring.

D4b -- GATING THE SUBSTRATE DRIFT FIELD (fixes the §5.47 audit finding).
  Audit: post-convergence eff=c*s=1 is constant and (Lc+I)^-1 @ 1 = 1, so
  D4's windows (>=600) gated the constant mode: a vacuous intervention.
  AMENDMENT v2 (pre-run, smoke-disclosed): the vacuity is WORSE than the
  audit said -- the D1 bearer rule converges eff=+1 in <20 steps (THETA=7
  with persistently wrong q crosses threshold at step ~5), so gating eff
  is identity for ANY window. D4b therefore gates the SUBSTRATE DRIFT
  field instead: per-node drift vectors V_j = centroid_j - P_j are
  propagated through the node graph: V_g = (Ln + I)^-1 V, Ln = Laplacian
  of the 4-NN chord graph of CURRENT node positions (recomputed each
  step, 19x19). Gate window applies V_g in place of V (unfrozen rows
  written); outside windows ungated drift.
  Arms (plastic SIGMA=inf; frozen SIGMA=1500 control, A/B only):
    N  none
    A  windows [600,1000) + [2400,3400)   (400+1000)
    B  windows [600,1600) + [3000,3400)   (1000+400)  same budget 1400
  LIVELINESS GATE (score before verdict): mean ||V_g - V||_F over
  unfrozen rows inside windows > 0.05. Fail -> NULL-intervention, no
  verdict (that IS the D4 finding generalized).
  Verdict gates as D4: P1 plastic |fitA-fitB| >= 0.02 for >=2/3 bodies;
  P3 frozen |fitA-fitB| <= 0.01 for 3/3. Mechanism readout: disp A vs B.

D6c -- DEVELOPING SUBSTRATE ON THE FATIGUE-BEARING ENGINE (open route i).
  D2 verbatim EXCEPT to_torch resizes eng.fatigue only when the node count
  changes (D4 semantics) -- native per-agent x per-subject gradual fatigue
  is preserved throughout development (D2 zeroed it every step).
  History A clean / B transient bearer-lesion [500,1500) 20% slots, frozen
  SIGMA=1500. Gate: P1 disp(P_A,P_B) > 0.05 with both acc > 0.95.
  Predictions: P2 same acc re-convergence as D2; P3 node counts match D2.

D6b -- DEVELOPMENTAL DEGENERACY PROBE (open route iv, ChatGPT concept).
  Same D6c finals (P_A,P_B near-identical expected). NEW body s2 =
  body_signs(9501) never seen in development. Fixed-record plastic probe:
  eng on P_A with eff = c_A * s2 FROZEN (no bearer adaptation), substrate
  drifts at ETA=0.01 never-frozen, 2000 steps, seed 9203; same for B.
  R1 RESOLVED if disp(P_A',P_B') > 0.05 AND > 2x control (two A-branch
  probes at seeds 9203/9204). Secondary bearer-adaptive cell reported only.

D6a -- HISTORY WRITTEN INTO EDGE WEIGHTS (open route iii, ChatGPT concept).
  Geometry fixed P0 by construction; edge memory on the 4-NN chord
  symmetrized graph over the 19 nodes. Co-activation Hebbian, NO decay:
  W[i,j] += co_i*co_j / N^2 per step (co = # agents q2==1 near node j).
  History A clean / B lesion [500,1500) 20%, fatigue kept (static substrate).
  E1 EDGE-MEMORY: dW = ||W_A-W_B||_F / sqrt(||W_A||^2+||W_B||^2) > 0.05
     with both acc > 0.95 AND > 2x control dW (clean vs clean, seeds
     9201 vs 9205 -- pure seed-noise edge divergence).
  E2 FUNCTIONAL READOUT: strength-weighted prefs Pw = P0 * (1 + 2*n_i),
     n_i = row-sum(W_i)/max row-sum; fit(c_A, W_A) vs fit(c_A, W_B):
     |difference| > 0.02 -> edge weights carry bearer-relevant structure.
  Interpretation logic (pre-registered): E1 PASS + disp(P,P)=0 (identical
  geometry by construction) => history CAN live in connectivity while
  geometry individuation fails -- direct test of the audit's claim that
  D2-D5 probed the wrong carrier.

Replication: local (5090) + x99 (A2, torch shares GPU with Strata). GPU
architectures differ -> NOT bit-identical; replication criterion is
identical verdicts and per-cell agreement within +/-0.02 on fits/dW.
Outputs: tegmark_bridge/outputs/d6_round.json (+ d6b_*/d6c_* finals npz).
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
N, STEPS, FIRST, PROBE = 128, 6000, 1000, 150
BETA, THETA, EPS = 0.9, 7.0, 0.15
ETA, SIGMA, K, DMIN, W, CAP = 0.002, 1500, 16, 0.45, 250, 24
SIGMA_FROZEN, SIGMA_PLASTIC = 1500, 10**9

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d6step>", "exec"), _ns)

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

def gate_matrix(near):
    A = np.zeros((N, N))
    A[np.arange(N), near] = 1.0
    Lc = np.diag(A.sum(1)) - A
    return np.linalg.inv(Lc + np.eye(N))

def disp_matched(PA, PB):
    D = 1.0 - np.abs(PA @ PB.T)
    return float(D.min(1).mean())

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

# ---------------- D4b: pre-convergence gating + liveliness ----------------
ARMS_B = [("none", []),
          ("early400_late1000", [(600, 1000), (2400, 3400)]),
          ("early1000_late400", [(600, 1600), (3000, 3400)])]

def run_gate(P_init, seed, signs, gates, sigma):
    eng = new_engine(STEPS)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
    P = P_init.copy()
    use = np.zeros(len(P)); frozen = np.zeros(len(P), dtype=bool)
    farrun = 0; accs = []
    devl = []  # ||H@eff-eff|| inside gated steps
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
        eng.agent_sign = torch.tensor(eff, dtype=torch.float32, device=DEV)
        eng.step()
        q2, near2 = side_of(eng, P)
        dist = 1.0 - np.abs(eng.u_t.double().cpu().numpy() @ P.T)
        far = (dist.min(1) > DMIN)
        V = np.zeros((len(P), 4)); cnt = np.zeros(len(P), dtype=int)
        for j in range(len(P)):
            m = (q2 == 1) & (near2 == j)
            cnt[j] = int(m.sum())
            if cnt[j] and not frozen[j]:
                V[j] = eng.u_t.double()[torch.tensor(m, dtype=torch.bool,
                          device=DEV)].mean(0).cpu().numpy() - P[j]
        if any(a0 <= t < a1 for a0, a1 in gates):
            Vg = drift_gate(P) @ V
            devl.append(float(np.linalg.norm(Vg - V)))
            V = Vg
        for j in range(len(P)):
            if cnt[j] and not frozen[j] and np.linalg.norm(V[j]) > 0:
                P[j] = P[j] + ETA * V[j]
                P[j] /= np.linalg.norm(P[j]) + 1e-12
                use[j] += cnt[j]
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
    return P, c, float(accs[-1]), (float(np.mean(devl)) if devl else 0.0)

# ---------------- D6c: D2 with fatigue preserved -------------------------
def run_dev_fatigue(P_init, seed, signs, lesion=False, sigma=SIGMA_FROZEN,
                    eta=ETA, adapt=True, c0=None, steps=STEPS, keep_edges=None):
    """D2 run_dev with (a) fatigue resized ONLY on node-count change,
    (b) optional bearer-adapt on/off, (c) optional edge-weight accumulation
    (keep_edges = symmetrized adjacency bool matrix) updated per step."""
    eng = new_engine(steps)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N) if c0 is None else c0.copy()
    e = np.zeros(N)
    P = P_init.copy()
    use = np.zeros(len(P)); frozen = np.zeros(len(P), dtype=bool)
    farrun = 0; Ms, gs, accs = [], [], []
    Wmat = np.zeros((len(P), len(P))) if keep_edges is not None else None
    last_n = -1
    for t in range(1, steps + 1):
        Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
        eng.prefs = Pt; eng.n_sub = Pt.shape[0]
        if eng.fatigue is None or eng.fatigue.shape[1] != Pt.shape[0]:
            eng.fatigue = torch.zeros(eng.N, Pt.shape[0], device=DEV)
        q, near = side_of(eng, P)
        if adapt:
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
        if Wmat is not None:
            co = np.zeros(len(P))
            for j in range(len(P)):
                co[j] = int(((q2 == 1) & (near2 == j)).sum())
            for i in range(len(P)):
                for j in range(i + 1, len(P)):
                    if keep_edges[i, j]:
                        inc = co[i] * co[j] / (N * N)
                        Wmat[i, j] += inc; Wmat[j, i] += inc
        dist = 1.0 - np.abs(eng.u_t.double().cpu().numpy() @ P.T)
        far = (dist.min(1) > DMIN)
        for j in range(len(P)):
            m = (q2 == 1) & (near2 == j)
            if m.any() and not frozen[j]:
                cen = eng.u_t.double()[torch.tensor(m, dtype=torch.bool,
                          device=DEV)].mean(0).cpu().numpy()
                P[j] = (1 - eta) * P[j] + eta * cen
                P[j] /= np.linalg.norm(P[j]) + 1e-12
                use[j] += int(m.sum())
                if use[j] > sigma: frozen[j] = True
        farrun = farrun + 1 if far.sum() >= K else 0
        if farrun == W and len(P) < CAP:
            cen = eng.u_t.double()[torch.tensor(far, device=DEV)].mean(0).cpu().numpy()
            cen /= np.linalg.norm(cen) + 1e-12
            P = np.r_[P, cen[None, :]]
            use = np.r_[use, [0.0]]; frozen = np.r_[frozen, [False]]
            if Wmat is not None:
                Wmat = np.pad(Wmat, ((0, 1), (0, 1)))
                keep_edges = np.pad(keep_edges, ((0, 1), (0, 1)))
            farrun = 0
        last_n = len(P)
        if t >= FIRST:
            u = eng.u_t.double()
            PPt = torch.tensor(np.r_[P, -P], dtype=torch.float64, device=DEV)
            Ms.append(u.mean(0).norm().item())
            idx = (u @ PPt.T).argmax(1)
            gs.append(((idx < len(P)).double().mean().item()
                       - (idx >= len(P)).double().mean().item()))
            accs.append(float((c * signs > 0).mean()))
    fit = float(np.mean(Ms)) * max(0.0, float(np.mean(gs)))
    return P, c, fit, float(accs[-1]), Wmat

# ---------------- D6a edge graph ----------------------------------------
def knn_edges(P, k=4):
    S = P @ P.T
    np.fill_diagonal(S, -2.0)
    A = np.zeros_like(S, dtype=bool)
    for i in range(len(P)):
        idx = np.argsort(-S[i])[:k]
        A[i, idx] = True; A[idx, i] = True
    np.fill_diagonal(A, False)
    return A

def drift_gate(Pn):
    S = Pn @ Pn.T
    np.fill_diagonal(S, -2.0)
    A = np.zeros_like(S)
    for i in range(len(Pn)):
        idx = np.argsort(-S[i])[:4]
        A[i, idx] = 1.0; A[idx, i] = 1.0
    L = np.diag(A.sum(1)) - A
    return np.linalg.inv(L + np.eye(len(Pn)))

res = {"d4b": {}, "d6c": {}, "d6b": {}, "d6a": {}}

# ============ D4b ============
print("== D4b pre-convergence gating ==", flush=True)
d4b_finals = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    r = {}; finals = {}
    for name, gates in ARMS_B:
        P, c, acc, live = run_gate(P0, SEED, s, gates, SIGMA_PLASTIC)
        fit = probe_pair(unit(P), c, s, PROBE_SEED)[2]
        finals[name] = (P, c, fit)
        r[f"plast_{name}"] = {"acc": acc, "fit": fit, "nodes": len(P), "live": live}
        print(f"body {bs} plast {name:18s} acc {acc:.3f} fit {fit:.3f} liveΔ {live:.3f}", flush=True)
    liv_ok = (r["plast_early400_late1000"]["live"] > 0.05
              and r["plast_early1000_late400"]["live"] > 0.05)
    d_ord = abs(finals["early400_late1000"][2] - finals["early1000_late400"][2])
    d_disp = disp_matched(unit(finals["early400_late1000"][0]),
                          unit(finals["early1000_late400"][0]))
    r["liv_ok"] = liv_ok; r["plast_d_fit"] = d_ord; r["plast_d_disp"] = d_disp
    for name, gates in ARMS_B[1:]:
        P2, c2, acc2, live2 = run_gate(P0, SEED, s, gates, SIGMA_FROZEN)
        fit2 = probe_pair(unit(P2), c2, s, PROBE_SEED)[2]
        r[f"frz_{name}"] = {"acc": acc2, "fit": fit2, "nodes": len(P2)}
        print(f"body {bs} frozen {name:18s} acc {acc2:.3f} fit {fit2:.3f}", flush=True)
    r["frz_d_fit"] = abs(r["frz_early400_late1000"]["fit"] - r["frz_early1400_late400"]["fit"])
    res["d4b"][bs] = r
    print(f"body {bs}: LIV {liv_ok} Δfit {d_ord:.4f} disp {d_disp:.4f} frzΔ {r['frz_d_fit']:.4f}", flush=True)
liv_all = all(res["d4b"][b]["liv_ok"] for b in BODY_SEEDS)
p1b = sum(1 for bs in BODY_SEEDS if res["d4b"][bs]["plast_d_fit"] >= 0.02)
p3b = sum(1 for bs in BODY_SEEDS if res["d4b"][bs]["frz_d_fit"] <= 0.01)
if not liv_all:
    v4b = "D4b NULL-INTERVENTION (gate never changed the drive; no verdict)"
elif p1b >= 2 and p3b == 3:
    v4b = "D4b_ORDERED_GATING POSITIVE"
elif p1b == 0 and p3b == 3:
    v4b = "D4b_ORDERED_GATING NULL-convergence"
else:
    v4b = "D4b_ORDERED_GATING MIXED"
res["d4b"]["verdict"] = v4b
print(f"P1 {p1b}/3 (Δfit>=0.02)  P3 {p3b}/3 (frzΔfit<=0.01)  -> {v4b}\n", flush=True)

# ============ D6c (+ finals reused by D6b) ============
print("== D6c developing substrate, fatigue preserved ==", flush=True)
d6c_finals = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    PA, cA, fA, accA, _ = run_dev_fatigue(P0, SEED, s, lesion=False)
    PB, cB, fB, accB, _ = run_dev_fatigue(P0, SEED, s, lesion=True)
    disp = disp_matched(unit(PA), unit(PB))
    rec = {"accA": accA, "accB": accB, "fitA": fA, "fitB": fB,
           "nodesA": len(PA), "nodesB": len(PB), "disp": disp,
           "rec_same": float((cA * cB > 0).mean())}
    d6c_finals[bs] = (PA, cA, PB, cB, s)
    res["d6c"][bs] = rec
    print(f"body {bs}: disp {disp:.4f} accA {accA:.3f} accB {accB:.3f} "
          f"fitA {fA:.3f} fitB {fB:.3f} nodes {len(PA)}/{len(PB)} "
          f"recAgree {rec['rec_same']:.3f}", flush=True)
sm6c = sum(1 for bs in BODY_SEEDS
           if res["d6c"][bs]["disp"] > 0.05 and res["d6c"][bs]["accA"] > 0.95
           and res["d6c"][bs]["accB"] > 0.95)
res["d6c"]["verdict"] = ("D6c_SUBSTRATE_MEMORY POSITIVE" if sm6c >= 2 else
                         "D6c_SUBSTRATE_MEMORY NULL-convergence")
print(f"P1 {sm6c}/3 (disp>0.05 & accs>0.95) -> {res['d6c']['verdict']}\n", flush=True)

# ============ D6b degeneracy probes ============
print("== D6b perturbation-response (developmental degeneracy) ==", flush=True)
S2 = body_signs(9501)  # novel body, never used in development
for bs in BODY_SEEDS:
    PA, cA, PB, cB, s = d6c_finals[bs]
    UA, UB = unit(PA), unit(PB)
    r0 = disp_matched(UA, UB)
    # fixed-record plastic probes under NOVEL body; no bearer adaptation
    PA1, _, _, _, _ = run_dev_fatigue(UA, 9203, S2, lesion=False, sigma=SIGMA_PLASTIC,
                                      eta=0.01, adapt=False, c0=cA, steps=2000)
    PB1, _, _, _, _ = run_dev_fatigue(UB, 9203, S2, lesion=False, sigma=SIGMA_PLASTIC,
                                      eta=0.01, adapt=False, c0=cB, steps=2000)
    PA2, _, _, _, _ = run_dev_fatigue(UA, 9204, S2, lesion=False, sigma=SIGMA_PLASTIC,
                                      eta=0.01, adapt=False, c0=cA, steps=2000)
    d_resp = disp_matched(unit(PA1), unit(PB1))
    d_ctrl = disp_matched(unit(PA1), unit(PA2))
    ok = d_resp > 0.05 and d_resp > 2.0 * d_ctrl
    # secondary: bearer-adaptive novel-body cell
    PA3, cA3, fA3, accA3, _ = run_dev_fatigue(UA, 9203, S2, lesion=False,
                                              sigma=SIGMA_PLASTIC, eta=0.01,
                                              c0=cA, steps=3000)
    PB3, cB3, fB3, accB3, _ = run_dev_fatigue(UB, 9203, S2, lesion=False,
                                              sigma=SIGMA_PLASTIC, eta=0.01,
                                              c0=cB, steps=3000)
    d_adapt = disp_matched(unit(PA3), unit(PB3))
    res["d6b"][bs] = {"r0": r0, "d_resp": d_resp, "d_ctrl": d_ctrl, "ok": ok,
                      "d_adapt": d_adapt, "fitA3": fA3, "fitB3": fB3}
    print(f"body {bs}: r0 {r0:.4f} resp {d_resp:.4f} ctrl {d_ctrl:.4f} "
          f"{'RESOLVED' if ok else 'degenerate'} | adaptive resp {d_adapt:.4f}", flush=True)
nres = sum(1 for bs in BODY_SEEDS if res["d6b"][bs]["ok"])
res["d6b"]["verdict"] = ("D6b_DEGENERACY_RESOLVED POSITIVE" if nres >= 2 else
                         "D6b_DEGENERACY_STANDS (history not readable from perturbation response)")
print(f"R1 {nres}/3 -> {res['d6b']['verdict']}\n", flush=True)

# ============ D6a edge-weight history ============
print("== D6a edge-weight history ==", flush=True)
EDG = knn_edges(unit(P0), k=4)
nedges = int(EDG.sum() // 2)
print(f"edge graph: {nedges} undirected edges over 19 nodes", flush=True)
def dW_norm(WA, WB):
    return float(np.linalg.norm(WA - WB) / np.sqrt(np.linalg.norm(WA) ** 2 + np.linalg.norm(WB) ** 2 + 1e-12))
for bs in BODY_SEEDS:
    s = body_signs(bs)
    PA, cA, fA, accA, WA = run_dev_fatigue(P0, SEED, s, lesion=False, keep_edges=EDG.copy())
    PB, cB, fB, accB, WB = run_dev_fatigue(P0, SEED, s, lesion=True, keep_edges=EDG.copy())
    PC, cC, fC, accC, WC = run_dev_fatigue(P0, 9205, s, lesion=False, keep_edges=EDG.copy())
    dW = dW_norm(WA, WB); dWc = dW_norm(WA, WC)
    ok1 = dW > 0.05 and dW > 2.0 * dWc and accA > 0.95 and accB > 0.95
    # E2 functional readout: strength-weighted prefs
    def wpref(W):
        n = W.sum(1); n = n / (n.max() + 1e-12)
        return P0 * (1.0 + 2.0 * n)[:, None]
    fit_own = probe_pair(wpref(WA), cA, s, PROBE_SEED)[2]
    fit_cross = probe_pair(wpref(WB), cA, s, PROBE_SEED)[2]
    fit_plain = probe_pair(unit(P0), cA, s, PROBE_SEED)[2]
    e2 = abs(fit_own - fit_cross)
    ok2 = e2 > 0.02
    res["d6a"][bs] = {"dW": dW, "dW_ctrl": dWc, "ok1": ok1,
                      "fit_own_W": fit_own, "fit_cross_W": fit_cross,
                      "fit_plain": fit_plain, "E2_gap": e2, "ok2": ok2,
                      "accA": accA, "accB": accB}
    print(f"body {bs}: dW {dW:.4f} ctrl {dWc:.4f} -> E1 {'PASS' if ok1 else 'FAIL'} | "
          f"fit ownW {fit_own:.3f} crossW {fit_cross:.3f} plain {fit_plain:.3f} "
          f"E2gap {e2:.4f} {'PASS' if ok2 else 'FAIL'}", flush=True)
n1 = sum(1 for bs in BODY_SEEDS if res["d6a"][bs]["ok1"])
n2 = sum(1 for bs in BODY_SEEDS if res["d6a"][bs]["ok2"])
res["d6a"]["verdict"] = ("D6a_EDGE_MEMORY POSITIVE" if n1 >= 2 else
                         "D6a_EDGE_MEMORY NULL (accumulated co-activation washes out)")
res["d6a"]["E2_count"] = n2
print(f"E1 {n1}/3 -> {res['d6a']['verdict']} | E2 {n2}/3\n", flush=True)

json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
          "d6_round.json"), "w"), indent=1, default=list)
print("ALL_EXIT", flush=True)
