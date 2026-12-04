"""Q7b — INVARIANT RE-AUDIT OF E6 (confidence-ladder row: "market-derived
geometries host persistent entities — needs invariant-measurement audit").
Re-runs the E6-deep window loop (same windows, same engine settings, same
seeds 9201/9202, mode-sign control seed 9201) but records E8-grade
rotation-invariant order parameters per window:
    Mbar, capbar over steps 500..1500
No edge/forward-return scoring (that lane is closed; E6-deep null stands).
Question: do LOCKED windows in real market geometry show invariant
concentration (high M) and does the mode-sign control collapse it — i.e.
is market entity existence claimable frame-free?
Run: python tegmark_bridge/q7b_e6_invariants.py
"""
import sys, os
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine
from universality_test import make_macro_centers

W = 126; STEP_D = 5; STEPS = 1500; N = 128; FIRST = 500
RET = pd.read_csv(r"E:\lpf_data\returns_deep.csv", parse_dates=["date"]).set_index("date")
RET = RET.dropna(axis=1, how="all")
MC = make_macro_centers("s3", 24, "cpu").numpy().astype(np.float64)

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

def run_entity_inv(P, seed):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    M = np.zeros(STEPS); cap = np.zeros(STEPS)
    for t in range(STEPS):
        eng.step()
        u = eng.u_t.cpu().numpy()
        m = u.mean(0); mm = np.linalg.norm(m)
        M[t] = mm; cap[t] = float((u @ (m / max(mm, 1e-9)) >= 0.5).mean())
    B = eng.hist_macro_basin[:, FIRST:STEPS].cpu().numpy()
    occ = np.array([np.bincount(B[:, t], minlength=24) for t in range(B.shape[1])]).T.astype(float)
    share = occ.max(0).mean() / N
    lead_t = np.array([np.bincount(B[:, t], minlength=24).argmax() for t in range(B.shape[1])])
    nchanges = int((lead_t[1:] != lead_t[:-1]).sum())
    return (float(share), int(np.bincount(lead_t).argmax()), nchanges,
            float(M[FIRST:].mean()), float(cap[FIRST:].mean()))

rows = []
dates = RET.index
for end in range(W + 60, len(dates), STEP_D):
    d1 = dates[end - 1]
    df = RET.iloc[end - W:end].dropna(axis=1, how="any")
    if df.shape[1] < 20: continue
    P, cols = window_prefs(df)
    rng = np.random.default_rng(end)
    P_rand = P * rng.choice([-1.0, 1.0], size=(1, 4))
    s1, l1, n1, m1, c1 = run_entity_inv(P, 9201)
    s2, l2, n2, m2, c2 = run_entity_inv(P, 9202)
    sr, lr, nr, mr, cr = run_entity_inv(P_rand, 9201)
    rec = {"date": str(d1.date()), "n_tickers": P.shape[0],
           "share": (s1+s2)/2, "nchg": n1+n2, "lead": l1,
           "M": (m1+m2)/2, "cap": (c1+c2)/2,
           "M_rand": mr, "cap_rand": cr, "share_rand": sr}
    rows.append(rec)
    if len(rows) % 25 == 0: print(len(rows), rec, flush=True)

DF = pd.DataFrame(rows)
DF.to_csv(os.path.join(ROOT, "tegmark_bridge/outputs/q7b_e6_invariants_series.csv"), index=False)
DF["state"] = np.where(DF.nchg == 0, "LOCKED", np.where(DF.nchg <= 500, "MIGRATING", "BOILING"))
print("\n== invariant summary by state ==")
for st in ["LOCKED", "MIGRATING", "BOILING"]:
    v = DF[DF.state == st]
    print(f"{st:9s} n={len(v):3d} M={v.M.mean():.3f} cap={v.cap.mean():.3f} "
          f"M_rand={v.M_rand.mean():.3f} cap_rand={v.cap_rand.mean():.3f}")
lk = DF[DF.state == "LOCKED"]
print("LOCKED M vs M_rand paired corr:", round(float(lk.M.corr(lk.M_rand)), 3))
print("corr(M, share) all windows:", round(float(DF.M.corr(DF["share"])), 3))
# verdict: market entity existence frame-free?
frac = float((lk.M > 0.5).mean()) if len(lk) else 0.0
print(f"VERDICT inputs: LOCKED windows with M>0.5: {frac:.3f} "
      f"(LOCKED M mean {lk.M.mean():.3f} vs control {lk.M_rand.mean():.3f})")
print("WROTE q7b_e6_invariants_series.csv rows", len(DF))
