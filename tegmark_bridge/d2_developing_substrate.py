"""D2 / developing substrate + transplant battery (T1-T5, condensed).

Audit (5.43) gap 2: the substrate P never changes -- topology measures,
never participates. External review (adopted): make the substrate
develop in-lifetime and run a transplant battery to locate whether
developmental information resides in bearer, substrate, or the RELATIONSHIP.

D2b pre-registration (D2a parameter discovery disclosed below):

SUBSTRATE DEVELOPMENT (use-dependent, permanentized):
  drift: each preference node j moves toward the attracted agents'
    centroid at rate eta = 0.002 per step (use refines the node);
  consolidation: node j accumulates use counter; once counter > SIGMA=1500
    the node is FROZEN (no further drift; permanentized structure);
  addition: if >=K=16 agents sit farther than dmin=0.45 from every node
    for W=250 consecutive steps, promote a new node at their centroid
    (permanent; cap 24 nodes).
BEARER: D1 enacted rule (theta=7, beta=0.9, eps=0.15) -- self-grown record.

CELLS (3 bodies x seeds 9201/9202/9203):
 H1/H2 histories: identical 4000-step developmental phase; H2 injects a
   transient bearer-lesion window (steps 500-1500: force 20% of slots to
   wrong effective sign; removed after 1500). Both systems re-converge
   bearer accuracy to ~1 (D1 rule).
 SUBSTRATE-MEMORY GATE (core): after re-convergence, node sets P_A vs P_B
   (same init, matched by nearest-neighbor) differ by
   mean displacement > 0.05 with BOTH bearer accuracies > 0.95
   -> the substrate retains a history the bearer has overwritten.
 T-CELLS (hostability, frozen bearer+substrate, 1500-step probes, fit/γ):
   T0 (c_A, P_A) own pair       baseline
   T1 (c_fresh=1, P_A)          bearer reset, developed substrate kept
   T2 (c_A, P_fresh)            substrate reset, developed bearer kept
   T4 (c_A, P_B)                exchange developed substrates
   T5 (relationship probe):     compare T0/T4 symmetry: if
        |fit(c_A,P_A) - fit(c_B,P_B)| > |fit(c_A,P_B) - fit(c_B,P_A)|
        holds strongly, identity has a pair-specific (relationship) part.
 PREDICTIONS (pre-registered):
   P1 substrate-memory: displacement > 0.05 -> POSITIVE/NEGATIVE logged.
   P2 T2 (substrate reset) still hosts the body: fit(c_A, P_fresh) > 0.55
      (body knowledge is substrate-agnostic: c=s drives attraction to
      whatever nodes exist) -- NULL for bearer-side history, by design.
   P3 T4 cross-substrate: fit within 0.15 of T0 (same prediction).
   P4 T5 relationship term: asymmetry test above; NO pair-specific term
      predicted (P2/P3 jointly foreclose it) -- this cell is designed to
      FAIL if bearer knowledge is the only carrier. A PASS would be the
      discovery result.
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
N, STEPS, FIRST, PROBE = 128, 6000, 1000, 150
BETA, THETA, EPS = 0.9, 7.0, 0.15
ETA, SIGMA, K, DMIN, W, CAP = 0.002, 1500, 16, 0.45, 250, 24

import inspect, textwrap
_src = inspect.getsource(UniversalEngine.step)
anchor = "new_u = u + self.steering_strength * drive"
assert anchor in _src, "anchor moved in engine source"
_src = _src.replace(anchor, "drive = self.agent_sign.unsqueeze(1) * drive\n        " + anchor)
_src = textwrap.dedent(_src)
_ns = dict(UniversalEngine.__dict__); _ns.update(vars(sys.modules["universality_test"]))
exec(compile(_src, "<d2step>", "exec"), _ns)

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

def body_signs(bs):
    rng = np.random.RandomState(bs)
    s = np.ones(N); s[rng.choice(N, N // 2, replace=False)] = -1.0
    return s

def unit(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)

class Dev:
    """developmental substrate state"""
    def __init__(self):
        self.P = P0.copy()
        self.use = np.zeros(len(self.P))
        self.frozen = np.zeros(len(self.P), dtype=bool)
        self.farrun = 0
    def to_torch(self, eng):
        Pt = torch.tensor(self.P, dtype=torch.float32, device=DEV)
        eng.prefs = Pt; eng.n_sub = Pt.shape[0]
        eng.fatigue = torch.zeros(eng.N, Pt.shape[0], device=DEV)

def side_of(eng, P):
    PP = np.r_[P, -P]
    with torch.no_grad():
        idx = (eng.u_t.double() @ torch.tensor(PP, dtype=torch.float64, device=DEV).T).argmax(1)
    idx = idx.cpu().numpy()
    q = (idx < len(P)).astype(np.int8)
    near = idx % len(P)
    return q, near

def update_substrate(eng, d, q, near):
    # drift (use refines nodes), except frozen
    for j in range(len(d.P)):
        m = (q == 1) & (near == j)
        if m.any() and not d.frozen[j]:
            cen = eng.u_t.double()[m.cpu()].mean(0).cpu().numpy()
            d.P[j] = (1 - ETA) * d.P[j] + ETA * cen
            d.P[j] /= np.linalg.norm(d.P[j]) + 1e-12
            d.use[j] += int(m.sum())
            if d.use[j] > SIGMA:
                d.frozen[j] = True
    # addition rule
    dist = 1.0 - np.abs(eng.u_t.double().cpu().numpy() @ d.P.T)  # chord-ish
    far = (dist.min(1) > DMIN)
    if far.sum() >= K:
        d.farrun += 1
    else:
        d.farrun = 0
    if d.farrun >= W and len(d.P) < CAP:
        cen = eng.u_t.double()[torch.tensor(far, device=DEV)].mean(0).cpu().numpy()
        cen /= np.linalg.norm(cen) + 1e-12
        d.P = np.r_[d.P, cen[None, :]]
        d.use = np.r_[d.use, [0.0]]
        d.frozen = np.r_[d.frozen, [False]]
        d.farrun = 0

def run_dev(P_init_dev: Dev, seed, signs, lesion=False):
    eng = SignEngine(N=N, device=DEV, steps=STEPS, manifold="s3",
                     topology="random", fatigue_type="gradual")
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    c = np.ones(N); e = np.zeros(N)
    d = Dev(); d.P = P_init_dev.copy()
    Ms, gs, accs = [], [], []
    farrun = 0
    for t in range(1, STEPS + 1):
        d.to_torch(eng)
        q, near = side_of(eng, d.P)
        # bearer enacted rule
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
        # substrate development (post-step view)
        q2, near2 = side_of(eng, d.P)
        # drift/add on the substrate channel
        dist = 1.0 - np.abs(eng.u_t.double().cpu().numpy() @ d.P.T)
        far = (dist.min(1) > DMIN)
        for j in range(len(d.P)):
            m = (q2 == 1) & (near2 == j)
            if m.any() and not d.frozen[j]:
                cen = eng.u_t.double()[m.cpu()].mean(0).cpu().numpy()
                d.P[j] = (1 - ETA) * d.P[j] + ETA * cen
                d.P[j] /= np.linalg.norm(d.P[j]) + 1e-12
                d.use[j] += int(m.sum())
                if d.use[j] > SIGMA: d.frozen[j] = True
        farrun = farrun + 1 if far.sum() >= K else 0
        if farrun == W and len(d.P) < CAP:
            cen = eng.u_t.double()[torch.tensor(far, device=DEV)].mean(0).cpu().numpy()
            cen /= np.linalg.norm(cen) + 1e-12
            d.P = np.r_[d.P, cen[None, :]]
            d.use = np.r_[d.use, [0.0]]; d.frozen = np.r_[d.frozen, [False]]
            farrun = 0
        if t >= FIRST:
            u = eng.u_t.double()
            PPt = torch.tensor(np.r_[d.P, -d.P], dtype=torch.float64, device=DEV)
            Ms.append(u.mean(0).norm().item())
            idx = (u @ PPt.T).argmax(1)
            gs.append(((idx < len(d.P)).double().mean().item()
                       - (idx >= len(d.P)).double().mean().item()))
            accs.append(float((c * signs > 0).mean()))
    return d, c, (float(np.mean(Ms)), float(np.mean(gs)),
                  float(np.mean(Ms)) * max(0.0, float(np.mean(gs)))), float(accs[-1])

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
    """mean nearest-neighbor displacement (P may differ in node count)."""
    D = 1.0 - np.abs(PA @ PB.T)
    return float(D.min(1).mean())

res = {}
for bs in BODY_SEEDS:
    s = body_signs(bs)
    dA, cA, fA, accA = run_dev(P0, SEED, s, lesion=False)
    dB, cB, fB, accB = run_dev(P0, SEED, s, lesion=True)
    r = {"acc_A": accA, "acc_B": accB, "fitA": fA[2], "fitB": fB[2],
         "nodesA": len(dA.P), "nodesB": len(dB.P),
         "disp": disp_matched(dA.P, dB.P)}
    PAr, PBr = unit(dA.P), unit(dB.P)
    r["T0_A_own"] = probe_pair(PAr, cA, s, 9202)
    r["T0_B_own"] = probe_pair(PBr, cB, s, 9202)
    r["T1_freshbearer_Asub"] = probe_pair(PAr, np.ones(N), s, 9202)
    r["T2_devbearer_freshsub"] = probe_pair(unit(P0), cA, s, 9202)
    r["T4_Abearer_Bsub"] = probe_pair(PBr, cA, s, 9202)
    r["T4_Bbearer_Asub"] = probe_pair(PAr, cB, s, 9202)
    res[bs] = r
    print(f"body {bs}:", json.dumps(r), flush=True)

sm = sum(1 for bs in BODY_SEEDS
         if res[bs]["disp"] > 0.05 and res[bs]["acc_A"] > 0.95 and res[bs]["acc_B"] > 0.95)
p2 = sum(1 for bs in BODY_SEEDS if res[bs]["T2_devbearer_freshsub"][2] > 0.55)
p3 = sum(1 for bs in BODY_SEEDS
         if abs(res[bs]["T4_Abearer_Bsub"][2] - res[bs]["T0_A_own"][2]) < 0.15)
# P4 relationship: own-pair spread vs cross-pair spread per body
rel = 0
for bs in BODY_SEEDS:
    r = res[bs]
    own_gaps = sorted(x[2] for x in (r["T0_A_own"], r["T0_B_own"]))
    cross_gaps = sorted(x[2] for x in (r["T4_Abearer_Bsub"], r["T4_Bbearer_Asub"]))
    own_spread = own_gaps[1] - own_gaps[0]
    cross_spread = cross_gaps[1] - cross_gaps[0]
    r["P4_own_spread"], r["P4_cross_spread"] = own_spread, cross_spread
    if own_spread > cross_spread + 0.05:
        rel += 1
print("P1 SUBSTRATE-MEMORY:", f"{sm}/3 bodies (displacement>0.05 & both acc>0.95)")
print("P2 bearer-history-agnostic:", f"{p2}/3 (fit(c_A,P_fresh)>0.55)")
print("P3 substrate-swap-tolerant:", f"{p3}/3 (|T4-T0|<0.15)")
print("P4 relationship pair-specificity:", f"{rel}/3 bodies (own-pair spread"
      " exceeds cross-pair spread by >0.05; prediction: 0/3)",
      {str(b): (round(res[b]["P4_own_spread"], 3),
                round(res[b]["P4_cross_spread"], 3)) for b in BODY_SEEDS})
json.dump(res, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
          "d2_substrate.json"), "w"), indent=1, default=list)
