"""E8 — symmetry equivalence + observational absence (external audit 2026-12-05).

PRE-REGISTERED BEFORE RUNNING (2026-12-05). Motivated by external audit catch:
the 600-cell symmetry group is VERTEX-TRANSITIVE, so del1_s1, del1_s2, del1_s3
are intrinsically the SAME geometry in three orientations. E7's "three victims,
three fates" is therefore one of:
  (A) observational artifact  — fixed measuring grid resolves equivalent
      orientations differently (the "observational absence" case, §4 of law);
  (B) finite-sampling effect;
  (C) implementation-level symmetry breaking in the engine.

E8a ROTATION-INVARIANT ORDER PARAMETERS (decides A vs C at the level of state):
  configs del1_s1/s2/s3 + controls full, anti12; seeds 9101-9105; 4000 steps.
  Record every step (after FIRST=500 transient):
    M(t)   = || mean_i u_i(t) ||          (mean resultant length, invariant)
    cap(t) = fraction of agents within 60 deg of the current mean direction
             (invariant axis; skipped if M < 0.05)
  Also cov-spectrum (top-4 eigenvalues of (1/N) sum u u^T) at t=3999.
  DECISION (pre-registered): config s1/s2/s3 have the SAME fate iff for each
  invariant metric the between-config difference of means is <= the maximum
  within-config seed spread. If instead s3 separates from s1/s2 on M or cap,
  the engine breaks the polytope symmetry somewhere (report where, if found).
  Controls: full/anti12 must have low M (expected ~0.1) - if not, metrics wrong.

E8b TWIN TRANSPORT (B3-style, decides A vs B at trajectory level):
  R_ab = H_{da+db} H_{da} (two Householder reflections, det +1) maps deleted
  vertex da -> db, fixed before running. For each seed k in {9101,9102,9103}:
    native runs: engine P_s1, P_s2, P_s3 with initial u_t captured per seed;
    twin runs:   engine P_s3 with initial u_t <- u_t^{s1} @ R_13^T and
                 u_t^{s2} @ R_23^T (same seeds).
  Twin trajectory should equal native-s1 trajectory rotated by R_13 up to
  noise non-equivariance (engine noise is drawn in fixed coordinates; drift
  quantified as mean agent-wise angular mismatch between twin and rotated
  native at t=3999).
  DECISION: twin is equivalent to native s3 iff
    TV(transported twin occupancy, native s3 occupancy, same seed)
    <= 2 x mean pairwise TV across native s3 seed pairs.
  Secondary readout: fixed-grid leader fate of twins vs natives - directly
  measures how much of E7's "lottery" is grid-orientation.

E8c WEIGHTED RESTORATION LADDER on the hosting s3 configuration:
  restore deleted vertex with weight w in {0, 0.25, 0.5, 0.75, 1.0} as pref
  ROW NORM AFTER normalization (B4a semantics; make_engine normalizes rows,
  weights applied post-build on eng.prefs). 3 seeds (9101-9103).
  PREDICTION: invariant share/M decreases monotonically toward the full-cell
  death state at w=1 (dosage clause on a second substrate).

Run: python tegmark_bridge/e8_symmetry.py
"""
import sys, os, json
import numpy as np
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
from universality_test import boundary_metrics
from d1_autopsy import make_engine
from graphs import six00_cell

_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64)
V600 = V600 / np.linalg.norm(V600, axis=1)[:, None]
N, STEPS, FIRST = 128, 4000, 500

def drop(P, idx):
    mask = np.ones(len(P), bool); mask[idx] = False
    return P[mask]

dels = {s: int(np.random.RandomState(100 + s).randint(120)) for s in (1, 2, 3)}
P_of = {"del1_s1": drop(V600, [dels[1]]),
        "del1_s2": drop(V600, [dels[2]]),
        "del1_s3": drop(V600, [dels[3]]),
        "full": V600}
key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
pairs = [(i, key[tuple(np.round(-V600[i], 6))]) for i in range(120)
         if i < key[tuple(np.round(-V600[i], 6))]]
pick = np.random.RandomState(17).choice(60, 12, replace=False)
anti_idx = np.sort(np.array([x for p in pick for x in pairs[p]]))
P_of["anti12"] = drop(V600, anti_idx)


def householder(a):
    return np.eye(4) - 2 * np.outer(a, a)


def rot_map(a, b):
    """SO(4) rotation mapping unit a -> b (two reflections)."""
    return householder((a + b) / np.linalg.norm(a + b)) @ householder(a)


def occ_stats(occ, n=N):
    occ = occ[FIRST:]
    lead = occ.argmax(1)
    runs = []; cur = lead[0]; ln = 1
    for t in range(1, len(occ)):
        if lead[t] == cur: ln += 1
        else: runs.append(ln); cur = lead[t]; ln = 1
    runs.append(ln)
    thr = 0.2 * n
    births = int(((occ[:-1] < thr) & (occ[1:] >= thr)).sum())
    return dict(max_life=int(np.max(runs)), mean_life=round(float(np.mean(runs)), 1),
                births=births, nchg=len(runs) - 1,
                share=round(float((occ.max(1) / n).mean()), 3),
                leader=int(lead[-1]))


def run_engine(P, seed, u0_pre=None, prefs_w=None, rec_cov=False):
    torch.manual_seed(seed); np.random.seed(seed)
    eng = make_engine("cuda:0", N, STEPS, P, "s3")
    if prefs_w is not None:
        Pt = torch.tensor(prefs_w, dtype=torch.float32, device=eng.device)
        eng.prefs = Pt; eng.n_sub = Pt.shape[0]
        eng.fatigue = torch.zeros(N, Pt.shape[0], device=eng.device)
    if u0_pre is not None:
        eng.u_t = torch.tensor(u0_pre, dtype=torch.float32, device=eng.device)
        eng.u0 = eng.u_t.clone()
    u0 = eng.u_t.detach().cpu().numpy().copy()
    G1 = eng.macro_centers
    occ1 = np.zeros((STEPS, 24))
    M = np.zeros(STEPS); cap = np.zeros(STEPS); capn = 0
    for t in range(STEPS):
        eng.step()
        u = eng.u_t
        occ1[t] = np.bincount((u @ G1.T).argmax(1).cpu().numpy(), minlength=24)
        if t >= FIRST:
            un = u.detach().cpu().numpy()
            m = un.mean(0); mm = np.linalg.norm(m)
            M[t] = mm
            if mm > 0.05:
                cap[t] = float((un @ (m / mm) > 0.5).mean()); capn += 1
    out = dict(occ=occ1, u0=u0,
               Mbar=round(float(M[FIRST:].mean()), 4),
               capbar=round(float(cap[FIRST:].sum() / max(capn, 1)), 4),
               Mlast=round(float(M[-1]), 4),
               uT=eng.u_t.detach().cpu().numpy())
    if rec_cov:
        C = (eng.u_t.detach().cpu().numpy().T @ eng.u_t.detach().cpu().numpy()) / N
        out["cov_eig"] = [round(float(x), 4) for x in sorted(np.linalg.eigvalsh(C))[::-1]]
    return out


res = {"E8a": {}, "E8b": {}, "E8c": {}}

print("== E8a invariant order parameters ==", flush=True)
for name in ("full", "anti12", "del1_s1", "del1_s2", "del1_s3"):
    rows = []
    for seed in (9101, 9102, 9103, 9104, 9105):
        r = run_engine(P_of[name], seed, rec_cov=True)
        s = occ_stats(r["occ"])
        rows.append(dict(seed=seed, Mbar=r["Mbar"], capbar=r["capbar"],
                         cov_eig=r["cov_eig"], grid_std=s))
        print(f"{name} {seed} M={r['Mbar']:.3f} cap={r['capbar']:.3f} "
              f"eig={r['cov_eig']} grid(maxlife={s['max_life']}, share={s['share']})", flush=True)
    Mb = [x["Mbar"] for x in rows]; Cb = [x["capbar"] for x in rows]
    res["E8a"][name] = dict(M_mean=round(float(np.mean(Mb)), 4),
                            M_spread=round(float(np.max(Mb) - np.min(Mb)), 4),
                            cap_mean=round(float(np.mean(Cb)), 4),
                            cap_spread=round(float(np.max(Cb) - np.min(Cb)), 4),
                            seeds=rows)

print("== E8a verdict ==", flush=True)
for met in ("M", "cap"):
    means = {k: res["E8a"][k][f"{met}_mean"] for k in ("del1_s1", "del1_s2", "del1_s3")}
    spread = {k: res["E8a"][k][f"{met}_spread"] for k in ("del1_s1", "del1_s2", "del1_s3")}
    ok = all(abs(means[a] - means[b]) <= max(spread[a], spread[b])
             for a in means for b in means)
    res["E8a"][f"verdict_{met}"] = "SAME_FATE_ORIENTATION_ARTIFACT" if ok else "INTRINSIC_SPLIT"
    print(f"{met}: means={means} spreads={spread} -> {res['E8a'][f'verdict_{met}']}", flush=True)

print("== E8b twin transport ==", flush=True)
R13 = rot_map(V600[dels[1]], V600[dels[3]])
R23 = rot_map(V600[dels[2]], V600[dels[3]])
nat = {}
for name, seed in [(f"del1_s{i}", k) for i in (1, 2, 3) for k in (9101, 9102, 9103)]:
    nat[(name, seed)] = run_engine(P_of[name], seed)
def transported_twin(twin, R):
    return twin["occ"]  # twin occ recorded on fixed grid directly
# transported occupancy: agents rotated back; recompute assignment analytically
# (occ was argmax over fixed grid of u; transported = argmax over R-rotated grid)
def tv(p, q):
    p = p / p.sum(); q = q / q.sum()
    return float(0.5 * np.abs(p - q).sum())
# native s3 seed-band TV (occupancy averaged over window FIRST:)
def win(occ): return occ[FIRST:].sum(0)
s3 = {k: nat[("del1_s3", k)] for k in (9101, 9102, 9103)}
band = float(np.mean([tv(win(s3[a]["occ"]), win(s3[b]["occ"]))
                      for a, b in [(9101, 9102), (9101, 9103), (9102, 9103)]]))
for twin_name, R, src in (("twin_s1_on_s3", R13, "del1_s1"), ("twin_s2_on_s3", R23, "del1_s2")):
    rows = []
    for seed in (9101, 9102, 9103):
        u0 = nat[(src, seed)]["u0"]
        t = run_engine(P_of["del1_s3"], seed, u0_pre=u0 @ R.T)
        # angular mismatch twin vs rotated native (agentwise, final step)
        a = t["uT"] @ R  # rotate twin back into src frame
        b = nat[(src, seed)]["uT"]
        # match best permutation-free: use sorted cos to own trajectory norms
        cosang = np.clip((a * b).sum(1), -1, 1)
        mismatch = float(np.degrees(np.arccos(cosang)).mean())
        s = occ_stats(t["occ"])
        tv_val = tv(win(t["occ"]), win(s3[seed]["occ"]))
        rows.append(dict(seed=seed, grid=s, tv_vs_s3=round(tv_val, 4),
                         drift_deg=round(mismatch, 2)))
        print(f"{twin_name} {seed} grid(maxlife={s['max_life']},share={s['share']}) "
              f"TV_vs_s3={tv_val:.4f} (band {band:.4f}) drift={mismatch:.1f}deg", flush=True)
    equiv = all(r["tv_vs_s3"] <= 2 * band for r in rows)
    res["E8b"][twin_name] = dict(band=round(band, 5), equiv=equiv, seeds=rows)
    print(f"{twin_name} EQUIV={equiv}", flush=True)

print("== E8c weighted restoration on s3 ==", flush=True)
d3 = V600[dels[3]]
for w in (0.0, 0.25, 0.5, 0.75, 1.0):
    Pw = np.vstack([P_of["del1_s3"], d3])          # 120 rows, normalized
    Pw[-1] = Pw[-1] * w                            # row norm = weight
    Ms, sh = [], []
    for seed in (9101, 9102, 9103):
        r = run_engine(P_of["del1_s3"], seed, prefs_w=Pw)
        s = occ_stats(r["occ"]); Ms.append(r["Mbar"]); sh.append(s["share"])
    res["E8c"][f"w={w}"] = dict(M_mean=round(float(np.mean(Ms)), 4),
                                share_mean=round(float(np.mean(sh)), 4))
    print(f"w={w}: M={np.mean(Ms):.3f} share={np.mean(sh):.3f}", flush=True)

with open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e8_symmetry.json"), "w") as f:
    json.dump(res, f, indent=1, default=str)
print("SAVED outputs/e8_symmetry.json")
