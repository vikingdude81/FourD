"""Q7c — ROTATED-GRID TRANSPORT AUDIT of the E6 market entity (pre-registered).
Q7b (5.29): E8 scalars M/cap are degenerate for 4-vector drive; market-entity
evidence lives in basin-sequence observables (LOCKED dynasties, share). The
frame-free instrument is therefore the E7-style rotated-grid test:

Rotate the 24-cone macro measuring grid by ONE FIXED prespecified 4D rotation
R0 (RandomState(77): angle 0.7 rad in plane (0,1), 1.3 rad in plane (2,3)),
apply to eng.macro_centers, rerun every window with the same seeds (9201/9202),
same prefs. A real attractor of the DATA should keep its dynasty under rotation
of the measuring cones (basin LABELS may change; nchg=0 must persist);
grid-attached artifacts should not.

VERDICTS fixed before scoring:
 R1 frame-free entity: retention LOCKED (nchg_rot==0) >= 0.70 AND exceeds
    retention of MIGRATING+BOILING windows by >= 0.30 in absolute fraction.
 R2 control: sign-scrambled windows (seed 9201) LOCKED retention under
    rotation <= LOCKED retention on real prefs - 0.30.
Run: python tegmark_bridge/q7c_market_rotgrid.py
"""
import sys, os
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine

W = 126; STEP_D = 5; STEPS = 1500; N = 128; FIRST = 500
RET = pd.read_csv(r"E:\lpf_data\returns_deep.csv", parse_dates=["date"]).set_index("date")
RET = RET.dropna(axis=1, how="all")

# fixed prespecified rotation
_rs = np.random.RandomState(77)
a, b = 0.7, 1.3
R0 = np.eye(4)
c1, s1_ = np.cos(a), np.sin(a)
R0[:2, :2] = [[c1, -s1_], [s1_, c1]]
c2, s2_ = np.cos(b), np.sin(b)
R0[2:, 2:] = [[c2, -s2_], [s2_, c2]]

def window_prefs(df):
    X = df.values.astype(np.float64)
    cov = np.cov(X.T)
    cov = cov - np.diag(np.diag(cov)) + 0.05*np.trace(cov)/len(cov)*np.eye(len(cov))
    ev, V = np.linalg.eigh(cov)
    idx = np.argsort(ev)[::-1][:4]
    M = V[:, idx].T
    for i in range(4):
        j = np.argmax(np.abs(M[i]))
        if M[i, j] < 0: M[i] = -M[i]
    P = M.T; cols = np.array(df.columns)
    nrm = np.linalg.norm(P, axis=1); live = nrm > 1e-6
    return P[live]/nrm[live][:, None], cols[live]

def run_rot(P, seed):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    eng.macro_centers = eng.macro_centers @ torch.tensor(R0, dtype=eng.macro_centers.dtype, device=eng.macro_centers.device).T
    for t in range(STEPS):
        eng.step()
    B = eng.hist_macro_basin[:, FIRST:STEPS].cpu().numpy()
    occ = np.array([np.bincount(B[:, t], minlength=24) for t in range(B.shape[1])]).T.astype(float)
    share = occ.max(0).mean() / N
    lead_t = np.array([np.bincount(B[:, t], minlength=24).argmax() for t in range(B.shape[1])])
    nchanges = int((lead_t[1:] != lead_t[:-1]).sum())
    return float(share), nchanges

rows = []
dates = RET.index
for end in range(W + 60, len(dates), STEP_D):
    d1 = dates[end - 1]
    df = RET.iloc[end - W:end].dropna(axis=1, how="any")
    if df.shape[1] < 20: continue
    P, cols = window_prefs(df)
    rng = np.random.default_rng(end)
    P_rand = P * rng.choice([-1.0, 1.0], size=(1, 4))
    s1, n1 = run_rot(P, 9201)
    s2, n2 = run_rot(P, 9202)
    sr, nr = run_rot(P_rand, 9201)
    rows.append({"date": str(d1.date()), "share_rot": (s1+s2)/2, "nchg_rot": n1+n2,
                 "share_rand_rot": sr, "nchg_rand_rot": nr})
    if len(rows) % 25 == 0: print(len(rows), rows[-1], flush=True)

DF = pd.DataFrame(rows)
base = pd.read_csv(os.path.join(ROOT, "tegmark_bridge/outputs/q7b_e6_invariants_series.csv"))
DF = base[["date", "nchg", "share"]].merge(DF, on="date")
DF["state"] = np.where(DF.nchg == 0, "LOCKED", np.where(DF.nchg <= 500, "MIGRATING", "BOILING"))
DF["state_rand"] = np.where(DF.nchg_rand_rot == 0, "LOCKED", np.where(DF.nchg_rand_rot <= 500, "MIGRATING", "BOILING"))
DF.to_csv(os.path.join(ROOT, "tegmark_bridge/outputs/q7c_market_rotgrid.csv"), index=False)

lk = DF[DF.state == "LOCKED"]; ot = DF[DF.state != "LOCKED"]
ret_lk = float((lk.nchg_rot == 0).mean())
ret_ot = float((ot.nchg_rot == 0).mean())
lk_rand = DF[DF.state == "LOCKED"]  # control evaluated on the SAME real-LOCKED windows
ret_rand = float((lk_rand.nchg_rand_rot == 0).mean()) if len(lk_rand) else 0.0
print("\n== q7c verdicts ==")
print(f"LOCKED retention under grid rotation: {ret_lk:.3f} (n={len(lk)})")
print(f"non-LOCKED retention: {ret_ot:.3f} (n={len(ot)})")
print(f"R1 frame-free entity: {ret_lk >= 0.70 and ret_lk - ret_ot >= 0.30}")
print(f"sign-control rotated-LOCKED retention: {ret_rand:.3f} (n={len(lk_rand)})")
print(f"R2 control separation: {ret_rand <= ret_lk - 0.30}")
print(f"corr(share_rot, share_fixed) = {DF.share_rot.corr(DF.share):.3f}")
print("WROTE q7c_market_rotgrid.csv rows", len(DF))
