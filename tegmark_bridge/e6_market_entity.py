"""E6 — real-market entity lane.

Substrate geometry per rolling window = tickers embedded in the top-4
fp64 eigendirections of the window covariance (mode space as S^3).
Question: does the evolving market measurement space host FourD
entities, and do entity lifecycle events (crystallize / migrate /
boil) coincide with the fp64 spectral events (Oct-25 divergence,
Dec-25 reorg, Mar-26 drawdown, Nov-26 lock-in)?

Controls: mode-sign randomized + ticker-shuffled geometry per window.
"""
import sys, os, json
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine

W = 126; STEP_D = 7; STEPS = 1500; N = 128
RET = pd.read_csv(r"E:\lpf_data\returns_all.csv", parse_dates=["date"]).set_index("date")
RET = RET.dropna(axis=1, how="all")
COLS = list(RET.columns)

def window_prefs(df):
    """fp64 covariance -> top-4 mode loadings per ticker -> S^3 prefs."""
    X = df.values.astype(np.float64)
    cov = np.cov(X.T)
    cov = cov - np.diag(np.diag(cov)) + 0.05 * np.trace(cov) / len(cov) * np.eye(len(cov))
    ev, V = np.linalg.eigh(cov)
    idx = np.argsort(ev)[::-1][:4]
    M = V[:, idx].T  # 4 x p
    for i in range(4):  # sign convention: max-|.| loading positive
        j = np.argmax(np.abs(M[i])); 
        if M[i, j] < 0: M[i] = -M[i]
    P = M.T  # p x 4 ticker coordinates in mode space
    nrm = np.linalg.norm(P, axis=1)
    live = nrm > 1e-6
    return P[live] / nrm[live][:, None]

def run_entity(P, seed):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    for _ in range(STEPS): eng.step()
    B = eng.hist_macro_basin[:, 500:STEPS].cpu().numpy()
    occ = np.array([np.bincount(B[:, t], minlength=24) for t in range(B.shape[1])]).T.astype(float)
    p = occ.sum(1) / occ.sum()
    share = occ.max(0).mean() / N
    lead_t = np.array([np.bincount(B[:, t], minlength=24).argmax() for t in range(B.shape[1])])
    nchanges = int((lead_t[1:] != lead_t[:-1]).sum())
    tv_u = 0.5 * np.abs(p - 1/24).sum()
    return share, int(np.bincount(lead_t).argmax()), nchanges, float(tv_u)

vel = pd.read_csv(r"E:\lpf_data\metric_velocity.csv", parse_dates=["date"]).set_index("date")
ric = pd.read_csv(r"E:\lpf_data\metric_ricci.csv", parse_dates=["date"]).set_index("date")
snap = pd.read_csv(r"E:\lpf_data\metric_snapshot.csv", parse_dates=["date"]).set_index("date")

rows = []
dates = RET.index
for end in range(W + 60, len(dates), STEP_D):
    d0, d1 = dates[end - W], dates[end - 1]
    df = RET.iloc[end - W:end].dropna(axis=1, how="any")
    if df.shape[1] < 20: continue
    P = window_prefs(df)
    rng = np.random.default_rng(end)
    P_rand = P * rng.choice([-1.0, 1.0], size=(1, 4))  # mode-sign control
    P_shuf = P.copy(); rng.shuffle(P_shuf)             # ticker-shuffle control
    rec = {"date": str(d1.date()), "n_tickers": P.shape[0]}
    for tag, mat in (("", P), ("_rand", P_rand), ("_shuf", P_shuf)):
        s, l, nc, tv = run_entity(mat, 9201)
        s2, l2, nc2, tv2 = run_entity(mat, 9202)
        rec["share" + tag] = (s + s2) / 2; rec["lead" + tag] = l; rec["lead_rand2" + tag] = l2
        rec["nchg" + tag] = nc + nc2; rec["tvu" + tag] = (tv + tv2) / 2
    key = d1
    if key in vel.index:
        rec["spec_vel"] = float(vel.loc[key, "spec_vel"]); rec["top512"] = float(vel.loc[key, "top512"])
    else:  # nearest
        i = vel.index.get_indexer([key], method="nearest")[0]
        rec["spec_vel"] = float(vel.iloc[i]["spec_vel"]); rec["top512"] = float(vel.iloc[i]["top512"])
    if key in ric.index: rec["Ric_f"] = float(ric.loc[key, "Ric_f"])
    if key in snap.index: rec["top64"] = float(snap.loc[key, "top64"]) if "top64" in snap.columns else float("nan")
    rows.append(rec); print(rec, flush=True)

DF = pd.DataFrame(rows)
DF.to_csv(os.path.join(ROOT, "tegmark_bridge/outputs/e6_entity_series.csv"), index=False)
print("corr share vs top512:", float(DF["share"].corr(DF["top512"])))
print("corr share vs spec_vel:", float(DF["share"].corr(DF["spec_vel"])))
print("corr share vs Ric_f:", float(DF["share"].corr(DF["Ric_f"])))
print("WROTE e6_entity_series.csv rows", len(DF))
