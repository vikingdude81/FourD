"""Q7a — INVARIANT RE-AUDIT OF B4 (confidence-ladder row: "two distinct
structural death mechanisms — needs invariant-measurement audit").
Re-runs the EXACT b4_deformation.py configs (substrates, weights, rotation
planes, seeds 9201-9203, STEPS 4000, window W0..W1) but records the E8-grade
rotation-invariant order parameters at every step:
    M(t)   = || mean_i u_i(t) ||
    cap(t) = fraction within 60 deg of the instantaneous mean direction
plus the original fixed-grid readouts, so frame-dependent and frame-free
readouts are compared on identical runs.

Pre-registered verdicts (fixed before scoring):
 V1  dilution death is INVARIANT: M(gap w=1.0) < 0.3 while M(native19) > 0.8.
 V2  takeover death: for every disp_* config whose fixed-grid leader left
     basin 15: if M stays > 0.8 -> takeover is a FRAME effect (one invariant
     death mode: concentration loss); if M < 0.5 at any such config -> two
     invariant death mechanisms CONFIRMED.
 V3  hysteresis null survives invariance: |M(A-from-19) - M(A-from-20)| < 0.05
     at every w*.
Run: python tegmark_bridge/q7a_b4_invariants.py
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
P19, V20 = dodeca[:-1], dodeca[-1]
STEPS = 4000; W0, W1 = 1000, 4000; NB = 24
SEEDS = (9201, 9202, 9203)

def run_inv(P_raw, seed, warmP=None, warm_steps=0):
    torch.manual_seed(seed); np.random.seed(seed)
    eng = make_engine("cuda:0", 128, STEPS + warm_steps, P19, "s3")
    if warmP is not None:
        Pw = torch.tensor(np.asarray(warmP), dtype=torch.float32, device=eng.device)
        eng.prefs = Pw; eng.n_sub = Pw.shape[0]
        eng.fatigue = torch.zeros(eng.N, eng.n_sub, device=eng.device)
        for _ in range(warm_steps):
            eng.step()
    Pt = torch.tensor(np.asarray(P_raw), dtype=torch.float32, device=eng.device)
    eng.prefs = Pt; eng.n_sub = Pt.shape[0]
    eng.fatigue = torch.zeros(eng.N, eng.n_sub, device=eng.device)
    C = eng.macro_centers.cpu().numpy()
    occ = np.zeros(NB)
    M = np.zeros(STEPS); cap = np.zeros(STEPS); nsnap = 0
    for t in range(STEPS):
        eng.step()
        u = eng.u_t.cpu().numpy()
        m = u.mean(0); mm = np.linalg.norm(m)
        M[t] = mm
        cap[t] = float((u @ (m / max(mm, 1e-9)) >= 0.5).mean())
        if W0 <= t < W1:
            occ += np.bincount((u @ C.T).argmax(1), minlength=NB)
            nsnap += 1
    p = occ / occ.sum()
    H = eng.hist_macro_basin[:, W0:W1].cpu().numpy()
    tr = float((H[:, 1:] != H[:, :-1]).mean())
    return dict(leader=int(p.argmax()), share15=float(p[15]), tr=round(tr, 3),
                Mbar=float(M[W0:W1].mean()), capbar=float(cap[W0:W1].mean()),
                p=p)

def tv(a, b): return 0.5 * float(np.abs(a - b).sum())

out = {"rows": []}
def report(tag, P_raw, warmP=None, warm_steps=0):
    rws = []
    for sd in SEEDS:
        r = run_inv(P_raw, sd, warmP, warm_steps)
        row = dict(tag=tag, seed=sd, leader=r["leader"], share15=round(r["share15"], 3),
                   tr=r["tr"], Mbar=round(r["Mbar"], 4), capbar=round(r["capbar"], 4))
        out["rows"].append(row); rws.append(r)
        print(row, flush=True)
    return rws

native = report("native19", P19)
p_home = np.mean([r["p"] for r in native], axis=0)
report("dodeca20", dodeca)
report("gap_w0.00_dead", np.r_[P19, np.zeros((1, 4))])
for w in (0.2, 0.4, 0.6, 0.8, 1.0):
    report(f"gap_w{w:.2f}", np.r_[P19, [[w * x for x in V20]]])

torch.manual_seed(9201); np.random.seed(9201)
_e = make_engine("cuda:0", 128, 10, P19, "s3")
c15 = _e.macro_centers.cpu().numpy()[15]
S19 = P19 @ c15
near, far = int(S19.argmax()), int(S19.argmin())
for vi, vname in [(near, "near"), (far, "far")]:
    v = P19[vi]
    e2 = c15 - (c15 @ v) * v
    e2 /= np.linalg.norm(e2)
    for adeg in (30, 60, 90):
        a = np.radians(adeg)
        P = P19.copy()
        P[vi] = np.cos(a) * v + np.sin(a) * e2
        P /= np.linalg.norm(P, axis=1)[:, None]
        report(f"disp_{vname}{adeg}deg", P)

# B4b hysteresis under invariants: approach w* from dodeca19 vs from dodeca20
for wstar in (0.25, 0.5, 0.75):
    Pw = np.r_[P19, [[wstar * x for x in V20]]]
    A = report(f"hyw{wstar}_from19", Pw, warmP=P19, warm_steps=2000)
    B = report(f"hyw{wstar}_from20", Pw, warmP=dodeca, warm_steps=2000)
    dM = abs(A[0]["Mbar"] - B[0]["Mbar"])
    print(f"hy w*={wstar}: dM_seed0={dM:.4f} "
          f"TV(occ)={tv(A[0]['p'], B[0]['p']):.4f}", flush=True)

# ---- verdicts ----
def mm(tag):
    vals = [r["Mbar"] for r in out["rows"] if r["tag"] == tag]
    return float(np.mean(vals)) if vals else None
v1 = mm("gap_w1.00") is not None and mm("gap_w1.00") < 0.3 and mm("native19") > 0.8
disp_rows = [r for r in out["rows"] if r["tag"].startswith("disp_")]
moved = [r for r in disp_rows if r["leader"] != 15]
v2_two_deaths = any(r["Mbar"] < 0.5 for r in moved)
hy_err = []
for wstar in (0.25, 0.5, 0.75):
    a = mm(f"hyw{wstar}_from19"); b = mm(f"hyw{wstar}_from20")
    hy_err.append(abs(a - b))
v3 = all(e < 0.05 for e in hy_err)
verdict = dict(V1_dilution_death_invariant=v1,
               V2_two_invariant_deaths=v2_two_deaths,
               V3_hysteresis_null_survives=v3,
               moved_configs=[(r["tag"], r["seed"], r["Mbar"]) for r in moved],
               hy_dM=[round(e, 4) for e in hy_err])
out["verdicts"] = verdict
print(json.dumps(verdict, indent=1), flush=True)
json.dump(out, open(os.path.join(ROOT, "tegmark_bridge", "outputs",
                                 "q7a_b4_invariants.json"), "w"), indent=1)
print("WROTE q7a_b4_invariants.json")
