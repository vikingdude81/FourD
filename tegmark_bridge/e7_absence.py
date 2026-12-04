"""E7 — the 600-cell ABSENCE SURFACE (Law of Absence measurement-queue item 1).

PRE-REGISTERED BEFORE RUNNING (2026-12-05, per LAW_OF_ABSENCE.md §2.1 + external
audit protocol).

Question: on the maximally symmetric finite substrate (600-cell, 120 vertices,
antipodally closed), how much absence, placed how, is needed to host a
persistent entity — and does ANY amount of absence that PRESERVES antipodal
closure still host? The closure-preserving deletions are the sharpest
falsifier: raw absence-count predicts hosting; the closure law predicts death.

Substrates (all from the exact 600-cell vertex set, unit-normalized on S^3):
  full            120 vertices, closed control (E1 §5.9: died at seed 9001)
  del1_s{1,2,3}   single-vertex deletion (119 v), three different victims
  clus{4,12,24}   delete a geodesic CLUSTER of k vertices (seeded)
  disp{4,12,24}   delete k FAR-APART vertices (farthest-point sampling)
  anti{4,12}      delete k complete ANTIPODAL PAIRS (2k vertices) -> remaining
                  set is still antipodally closed (closure_frac must be 1.0)

Engine: d1_autopsy.make_engine (same UniversalEngine as E1/E2), N=128,
STEPS=4000, 3 seeds (9101-9103). Metric definitions identical to E1 watch
(leader runs, 20%-occupancy births, entropy) computed on the STANDARD macro
grid. INDEPENDENT OBSERVATION: a fixed random SO(4) rotation of the macro
grid is measured simultaneously in the same run; a hosted entity must show
persistence on BOTH grids (not be an artifact of the measuring grid).

Pre-registered verdict criteria:
  HOSTS_ENTITY : max leader life >= 500 steps on BOTH grids AND births >= 1
                 in >= 2 of 3 seeds
  ECOLOGY      : births >= 10 AND mean leader life in [5, 50] (sub600_8 regime)
  DEAD_FLICKER : births <= 1 AND mean leader life < 10
  (anything else: report as-is, no relabeling after the fact)

Pre-registered predictions (Law of Absence / closure theory):
  P1 full closes -> DEAD_FLICKER (3/3 seeds)
  P2 anti{4,12} (closed by construction) -> DEAD_FLICKER despite 8-24 absences
     (raw-count hypothesis would instead predict hosting: this is the fork)
  P3 del1 (119 v, closure broken) -> first substrate on this surface that may
     HOST an entity; if it hosts, minimal absence is sufficient
  P4 clus vs disp: whichever breaks more local symmetry should host sooner
     (dosage/placement clause)
Engine-phase probe: full closed cell at N=32 and N=512, seed 9101 (can a
different engine phase host the closed geometry?).

Run: python tegmark_bridge/e7_absence.py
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
N, STEPS = 128, 4000
MEAS_WINDOW = 1000  # (superseded: both grids now measured at every step)
FIRST = 500         # 500-step settling transient excluded from stats
                    # (amendment logged 2026-12-05 after first launch revealed
                    # unmeasured pre-window zeros masquerading as a leader run;
                    # no verdicts were scored before this fix)


def closure_frac(P):
    neg = -P
    idx = {tuple(np.round(r, 6)) for r in P}
    return sum(1 for r in np.round(neg, 6) if tuple(r) in idx) / len(P)


def so4(seed):
    r = np.random.RandomState(seed)
    A = r.randn(4, 4)
    Q, Rq = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


def del_cluster(k, seed):
    r = np.random.RandomState(seed)
    v = r.randint(120)
    sim = V600 @ V600[v]
    order = np.argsort(-sim)          # nearest (self first)
    return np.sort(order[:k])


def del_disp(k, seed):
    r = np.random.RandomState(seed)
    first = r.randint(120)
    chosen = [first]
    mind = np.linalg.norm(V600 - V600[first], axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(mind))
        chosen.append(nxt)
        d = np.linalg.norm(V600 - V600[nxt], axis=1)
        mind = np.minimum(mind, d)
    return np.sort(np.array(chosen))


def del_antipodal_pairs(npairs, seed):
    r = np.random.RandomState(seed)
    # pair each vertex with its exact negation
    key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
    pairs = []
    for i, v in enumerate(V600):
        j = key.get(tuple(np.round(-v, 6)))
        if j is not None and j > i:
            pairs.append((i, j))
    assert len(pairs) == 60, len(pairs)
    pick = r.choice(60, npairs, replace=False)
    idx = [x for p in pick for x in pairs[p]]
    return np.sort(np.array(idx))


def drop(P, idx):
    mask = np.ones(len(P), bool); mask[idx] = False
    return P[mask]


subs = {"full": V600}
for s in (1, 2, 3):
    subs[f"del1_s{s}"] = drop(V600, [np.random.RandomState(100 + s).randint(120)])
for k in (4, 12, 24):
    subs[f"clus{k}"] = drop(V600, del_cluster(k, 7))
    subs[f"disp{k}"] = drop(V600, del_disp(k, 13))
for k in (4, 12):
    subs[f"anti{k}"] = drop(V600, del_antipodal_pairs(k, 17))

ROT = so4(777)  # fixed independent-grid rotation, same for all runs
macro_rot_cache = {}

out = {}
for name, P in subs.items():
    rows = []
    for seed in (9101, 9102, 9103):
        torch.manual_seed(seed); np.random.seed(seed)
        eng = make_engine("cuda:0", N, STEPS, P, "s3")
        G1 = eng.macro_centers
        G2 = torch.tensor((ROT @ G1.cpu().numpy().T).T, dtype=G1.dtype,
                          device=G1.device)
        occ1 = np.zeros((STEPS, 24)); occ2 = np.zeros((STEPS, 24))
        for t in range(STEPS):
            eng.step()
            u = eng.u_t
            a1 = (u @ G1.T).argmax(1).cpu().numpy()
            a2 = (u @ G2.T).argmax(1).cpu().numpy()
            occ1[t] = np.bincount(a1, minlength=24)
            occ2[t] = np.bincount(a2, minlength=24)
        def stats(occ):
            occ = occ[FIRST:]   # skip 500-step settling transient
            lead = occ.argmax(1)
            runs = []; cur = lead[0]; ln = 1
            for t in range(1, len(occ)):
                if lead[t] == cur: ln += 1
                else: runs.append(ln); cur = lead[t]; ln = 1
            runs.append(ln)
            thr = 0.2 * N
            births = int(((occ[:-1] < thr) & (occ[1:] >= thr)).sum())
            ent = -((occ / N) * np.log((occ + 1e-9) / N)).sum(1).mean()
            share = (occ.max(1) / N).mean()
            return (ln := None) or dict(max_life=int(np.max(runs)),
                                        mean_life=round(float(np.mean(runs)), 1),
                                        births=births, nchg=len(runs) - 1,
                                        entropy=round(float(ent), 3),
                                        share=round(float(share), 3),
                                        leader=int(lead[-1]))
        s1 = stats(occ1); s2 = stats(occ2)
        mm = boundary_metrics(eng, n_shuffles=50)
        rows.append(dict(seed=seed, grid_std=s1, grid_rot=s2,
                         z=round(float(mm["null_z"]), 1),
                         tr=round(float(mm["transition_rate"]), 3)))
        print(name, rows[-1], flush=True)
    # verdict per pre-registered criteria
    ok = [r for r in rows if r["grid_std"]["max_life"] >= 500 and
          r["grid_rot"]["max_life"] >= 500 and r["grid_std"]["births"] >= 1]
    if len(ok) >= 2:
        verdict = "HOSTS_ENTITY"
    else:
        bs = [r["grid_std"]["births"] for r in rows]
        ml = [r["grid_std"]["mean_life"] for r in rows]
        if all(b >= 10 for b in bs) and all(5 <= m <= 50 for m in ml):
            verdict = "ECOLOGY"
        elif all(b <= 1 for b in bs) and all(m < 10 for m in ml):
            verdict = "DEAD_FLICKER"
        else:
            verdict = "INTERMEDIATE"
    out[name] = dict(n_vertices=len(P), closure_frac=round(closure_frac(P), 3),
                     verdict=verdict, seeds=rows)
    print(f"== {name}: nv={len(P)} closure={out[name]['closure_frac']} "
          f"VERDICT={verdict}", flush=True)

# engine-phase probe on the closed cell
for nprobe in (32, 512):
    torch.manual_seed(9101); np.random.seed(9101)
    eng = make_engine("cuda:0", nprobe, STEPS, V600, "s3")
    for _ in range(STEPS): eng.step()
    B = eng.hist_macro_basin[:, :STEPS].cpu().numpy()
    nb = int(B.max()) + 1
    occ = np.array([np.bincount(B[:, t].clip(0), minlength=nb) for t in range(STEPS)]).astype(float)
    lead = occ.argmax(1)
    runs = []; cur = lead[0]; ln = 1
    for t in range(1, STEPS):
        if lead[t] == cur: ln += 1
        else: runs.append(ln); cur = lead[t]; ln = 1
    thr = 0.2 * nprobe
    births = int(((occ[:-1] < thr) & (occ[1:] >= thr)).sum())
    key = f"full_N{nprobe}"
    out[key] = dict(n_vertices=120, closure_frac=1.0, n=N and nprobe,
                    births=births, max_life=int(np.max(runs)),
                    mean_life=round(float(np.mean(runs)), 1),
                    nchg=len(runs) - 1)
    print("PHASE", key, out[key], flush=True)

with open(os.path.join(ROOT, "tegmark_bridge", "outputs", "e7_absence.json"), "w") as f:
    json.dump(out, f, indent=1)
print("SAVED outputs/e7_absence.json")
