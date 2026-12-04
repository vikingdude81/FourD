"""E6-deep — entity watch + E6b edge scoring over the DEEP (2016-2026)
returns matrix. Same machinery and pre-registration as E6/E6b:
- per-window fp64 top-4 mode-space geometry of the LPF universe
- FourD engine N=128 x 1500 steps, 2 seeds; states LOCKED(nchg=0)/
  MIGRATING(1..500)/BOILING(>500)
- episode-level forward excess (h=20, equal-weight leader-basin
  portfolio vs SPY), permutation test.
Runs on returns_deep.csv; writes e6_deep_series.csv.
"""
import sys, os
import numpy as np
import pandas as pd
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine
from universality_test import make_macro_centers

W = 126; STEP_D = 5; STEPS = 1500; N = 128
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
    return share, int(np.bincount(lead_t).argmax()), nchanges

def fwd_excess(tickers, d1, h=20):
    i = RET.index.get_loc(d1)
    if i + h >= len(RET): return None
    cols = [t for t in tickers if t in RET.columns and t != "SPY"]
    if len(cols) < 3: return None
    pf = ((1 + RET[cols].iloc[i+1:i+1+h]).prod() - 1).mean()
    sp = (1 + RET["SPY"].iloc[i+1:i+1+h]).prod() - 1
    return pf - sp

rows = []
dates = RET.index
for end in range(W + 60, len(dates), STEP_D):
    d1 = dates[end - 1]
    df = RET.iloc[end - W:end].dropna(axis=1, how="any")
    if df.shape[1] < 20: continue
    P, cols = window_prefs(df)
    rng = np.random.default_rng(end)
    P_rand = P * rng.choice([-1.0, 1.0], size=(1, 4))
    s1, l1, n1 = run_entity(P, 9201)
    s2, l2, n2 = run_entity(P, 9202)
    share = (s1 + s2) / 2; nchg = n1 + n2; leader = l1
    bas = np.argmax(P @ MC.T, axis=1)
    ex20 = fwd_excess(cols[bas == leader], d1)
    ex_stat = fwd_excess(cols[bas == np.bincount(bas, minlength=24).argmax()], d1)
    ex_rand = fwd_excess(cols[bas == int(rng.integers(24))], d1)
    rec = {"date": str(d1.date()), "n_tickers": P.shape[0], "share": share,
           "share_rand": run_entity(P_rand, 9201)[0], "nchg": nchg,
           "lead": leader, "ex20": ex20, "ex_stat": ex_stat, "ex_rand": ex_rand}
    rows.append(rec)
    if len(rows) % 25 == 0: print(len(rows), rec, flush=True)

DF = pd.DataFrame(rows)
DF.to_csv(os.path.join(ROOT, "tegmark_bridge/outputs/e6_deep_series.csv"), index=False)

DF2 = DF.copy()
DF2["state"] = np.where(DF2.nchg == 0, "LOCKED", np.where(DF2.nchg <= 500, "MIGRATING", "BOILING"))
# episodes
eps, cur = [], None
for _, r in DF2.iterrows():
    if cur is None or r.state != cur["state"]:
        if cur: eps.append(cur)
        cur = {"state": r.state, "date": r.date, "ex20": r.ex20}
if cur: eps.append(cur)
E = pd.DataFrame(eps)
print("\n== DEEP episode-level ex20 ==")
for st in ["LOCKED", "MIGRATING", "BOILING"]:
    v = E[E.state == st]["ex20"].dropna().values
    print(f"{st:9s} n={len(v):3d} mean={np.mean(v)*100:+.2f}% pos={(v>0).sum()}/{len(v)}")
rngf = np.random.default_rng(11)
a = E[E.state == "LOCKED"]["ex20"].dropna().values
b = E[E.state == "BOILING"]["ex20"].dropna().values
if len(a) >= 3 and len(b) >= 3:
    obs = np.mean(a) - np.mean(b); pool = np.concatenate([a, b]); cnt = 0
    for _ in range(10000):
        rngf.shuffle(pool)
        if abs(np.mean(pool[:len(a)]) - np.mean(pool[len(a):])) >= abs(obs): cnt += 1
    print(f"LOCKED({len(a)}) vs BOILING({len(b)}): diff={obs*100:+.2f}% perm p={cnt/10000:.4f}")
print("control means: static=%.2f%% random-basin=%.2f%%" % (
    100*DF.ex_stat.dropna().mean(), 100*DF.ex_rand.dropna().mean()))
print("corr(share, ex20) = %.3f" % DF["share"].corr(DF["ex20"]))
print("WROTE e6_deep_series.csv rows", len(DF))
