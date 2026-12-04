"""E6b — PRE-REGISTERED forward-edge test of entity states.

Pre-registration (written before computing outcomes):
  States per window (from e6 series nchg over 2 seeds x 1000 steps):
    LOCKED: nchg == 0;  MIGRATING: 1..500;  BOILING: > 500.
  Portfolio: tickers whose fp64 mode-space vector falls in the engine
    leader basin (static argmax dot with the 24 macro centers, same
    replica rule as agent assignment); equal weight; benchmark SPY.
  Outcome: forward excess = portfolio cumret over next h business days
    minus SPY cumret, h in {5, 20}.
  Episodes: maximal runs of consecutive windows in the same state count
    as ONE event (overlapping-window dependence control).
  H1 (continuation): LOCKED -> positive forward excess.
  H2 (sterility risk): BOILING -> negative forward excess.
  Control C1: portfolio = STATIC largest basin (ignoring engine leader)
    -> tests whether the engine's choice of leader carries information
    beyond "where the dense cluster is".
  Stats: trimmed mean (10%), sign counts, permutation p (10k) on
    episode-level means. NO n-extrapolation; hypothesis-generating size.
"""
import sys, os
import numpy as np
import pandas as pd

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))

RET = pd.read_csv(r"E:\lpf_data\returns_all.csv", parse_dates=["date"]).set_index("date")
RET = RET.dropna(axis=1, how="all")
SER = pd.read_csv(os.path.join(ROOT, "tegmark_bridge/outputs/e6_entity_series.csv"), parse_dates=["date"])

# --- rebuild per-window geometry + static basin assignment (fp64) ---
from universality_test import make_macro_centers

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
    P = M.T
    cols = np.array(df.columns)
    nrm = np.linalg.norm(P, axis=1); live = nrm > 1e-6
    return P[live]/nrm[live][:, None], cols[live]

MC = make_macro_centers("s3", 24, "cpu").numpy().astype(np.float64)
bench = "SPY" if "SPY" in RET.columns else None
assert bench is not None, "SPY missing"

def fwd_excess(tickers, d1, h):
    i = RET.index.get_loc(d1)
    if i + h >= len(RET): return None
    cols = [t for t in tickers if t in RET.columns and t != bench]
    if len(cols) < 3: return None
    pf = ((1 + RET[cols].iloc[i+1:i+1+h]).prod() - 1).mean()  # equal-weight of per-ticker cumrets
    sp = (1 + RET[bench].iloc[i+1:i+1+h]).prod() - 1
    return pf - sp

rows = []
dates = RET.index
for _, r in SER.iterrows():
    end = r.date
    i = dates.get_indexer([end], method="nearest")[0]
    df = RET.iloc[i-W+1:i+1].dropna(axis=1, how="any") if False else RET.iloc[max(0,i-125):i+1].dropna(axis=1, how="any")
    P, cols = window_prefs(df)
    bas = np.argmax(P @ MC.T, axis=1)
    leader = int(r.lead)
    pf_eng = cols[bas == leader]
    big = np.bincount(bas, minlength=24).argmax()
    pf_stat = cols[bas == big]
    state = "LOCKED" if r.nchg == 0 else ("MIGRATING" if r.nchg <= 500 else "BOILING")
    rec = {"date": end, "state": state, "leader": leader, "static": int(big),
           "n_pf": len(pf_eng), "same": int(big == leader)}
    for h in (5, 20):
        rec[f"ex_eng{h}"] = fwd_excess(pf_eng, end, h)
        rec[f"ex_stat{h}"] = fwd_excess(pf_stat, end, h)
    rows.append(rec)

DF = pd.DataFrame(rows)
DF.to_csv(os.path.join(ROOT, "tegmark_bridge/outputs/e6b_edge_series.csv"), index=False)

def episodes(df, col):
    eps, cur = [], None
    for _, r in df.iterrows():
        if cur is None or r.state != cur["state"]:
            if cur is not None: eps.append(cur)
            cur = {"state": r.state, "date": r.date, col: r[col]}
        # episode-level outcome = first window of episode
    if cur: eps.append(cur)
    return pd.DataFrame(eps)

EPS = episodes(DF, "ex_eng20")
rng = np.random.default_rng(7)

def perm_p(a, b, n=10000):
    if len(a) < 3 or len(b) < 3: return float("nan"), len(a), len(b)
    obs = np.mean(a) - np.mean(b)
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(n):
        rng.shuffle(pool)
        if abs(np.mean(pool[:len(a)]) - np.mean(pool[len(a):])) >= abs(obs): cnt += 1
    return cnt / n, len(a), len(b)

print("== WINDOW level (n per state) ==")
for st in ["LOCKED", "MIGRATING", "BOILING"]:
    s = DF[DF.state == st]
    for h in (5, 20):
        v = s[f"ex_eng{h}"].dropna().values
        pos = (v > 0).sum()
        print(f"{st:9s} h={h:2d} n={len(v):2d} mean={np.mean(v)*100 if len(v) else 0:+.2f}% pos={pos}/{len(v)}")
print("control C1 (static largest basin, engine ignored):")
for st in ["LOCKED", "BOILING"]:
    s = DF[DF.state == st]
    v = s["ex_stat20"].dropna().values
    print(f"{st:9s} h=20 n={len(v):2d} mean={np.mean(v)*100 if len(v) else 0:+.2f}%")
print("engine leader == static largest basin in", int(DF['same'].sum()), "/", len(DF), "windows")

print("\n== EPISODE level ==")
for st in ["LOCKED", "MIGRATING", "BOILING"]:
    v = EPS[EPS.state == st]["ex_eng20"].dropna().values
    print(f"{st:9s} n={len(v):2d} mean={np.mean(v)*100 if len(v) else 0:+.2f}%")
a = EPS[EPS.state == "LOCKED"]["ex_eng20"].dropna().values
b = EPS[EPS.state == "BOILING"]["ex_eng20"].dropna().values
p, na, nb = perm_p(a, b)
print(f"LOCKED({na}) vs BOILING({nb}) ex20: perm p={p:.3f}")
print(DF.to_string(index=False, float_format=lambda x: f"{x:.4f}")[:2500])
print("WROTE e6b_edge_series.csv")
