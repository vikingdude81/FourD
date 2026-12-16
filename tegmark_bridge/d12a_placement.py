"""D12a — placement specificity of the D10c carrier claim (Q_placement).

Pre-registered in D12A_PREREG_2026-12-15.md BEFORE running. Retrospective
analysis of archived D10b/D10c artifacts only: no engine evaluation, no
fresh randomness. Rewire arms re-derived EXACTLY as d10c_rewire_carrier.py
(functions copied verbatim; rng seeds seed+81/91/92/101).

Gates:
  R0  re-derived spec_S/E/N round(x,4) == archived values (hard).
  P1  Spearman(Q_placement, damage) pooled n=20; permutation p (100k,
      seed 20261215); E-only subset n=10.
  P1b E-arm D_distribution vs D_labeled confound check.
  P2  exploratory: Spearman(damage, {dm1..dm4, spec}) — feeds D12b.
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tegmark_bridge", "outputs")
N = 24
PERM_N = 100_000
PERM_SEED = 20261215

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)

def lap(W):
    return np.diag(W.sum(1)) - W

# ---- verbatim from d10c_rewire_carrier.py -------------------------------
def rewire_delta_min(W, rng):
    W = W.copy()
    deg0 = W.sum(1).copy()
    nz = np.argwhere(np.triu(W > 0.01, 1))
    for _ in range(3 * len(nz)):
        if len(nz) < 4:
            break
        i, j = rng.choice(len(nz), 2, replace=False)
        (a1, b1), (a2, b2) = nz[i], nz[j]
        if len({a1, b1, a2, b2}) < 4:
            continue
        if W[a1, b2] >= 0.01 or W[a2, b1] >= 0.01:
            continue
        d = min(W[a1, b1], W[a2, b2])
        W[a1, b1] -= d; W[b1, a1] -= d
        W[a2, b2] -= d; W[b2, a2] -= d
        W[a1, b2] += d; W[b2, a1] += d
        W[a2, b1] += d; W[b1, a2] += d
        nz = np.argwhere(np.triu(W > 0.01, 1))
    assert np.max(np.abs(W.sum(1) - deg0)) < 1e-9
    return W

def rewire_edge_exact_scramble(W, rng):
    """Same support; swap weights between pairs of existing edges."""
    W = W.copy()
    deg0 = W.sum(1).copy()
    iu = np.triu_indices(N, 1)
    orig_multiset = np.sort(W[iu][W[iu] > 0.01])
    eA = np.argwhere(np.triu(W > 0.01, 1))
    m = len(eA)
    perm = rng.permutation(m)
    k = 0
    while k < m - 1:
        i, j = eA[perm[k]], eA[perm[k + 1]]
        w = W[i[0], i[1]]
        W[i[0], i[1]] = W[j[0], j[1]]; W[i[1], i[0]] = W[j[1], j[0]]
        W[j[0], j[1]] = w; W[j[1], j[0]] = w
        k += 2
    new_multiset = np.sort(W[iu][W[iu] > 0.01])
    assert orig_multiset.shape == new_multiset.shape
    assert np.max(np.abs(new_multiset - orig_multiset)) < 1e-12
    deg_rel = float(np.abs(W.sum(1) - deg0).sum() / max(deg0.sum(), 1e-9))
    return W, deg_rel

def rewire_null(W, rng):
    """Random 2-swaps with fresh weights: breaks degrees, multiset, adjacency."""
    W = W.copy()
    wmin, wmax = float(W[W > 0.01].min()), float(W[W > 0.01].max())
    nz = np.argwhere(np.triu(W > 0.01, 1))
    n_swaps = len(nz)
    done = 0
    tries = 0
    while done < n_swaps and tries < 10 * n_swaps:
        tries += 1
        if len(nz) < 4:
            break
        i, j = rng.choice(len(nz), 2, replace=False)
        (a1, b1), (a2, b2) = nz[i], nz[j]
        if len({a1, b1, a2, b2}) < 4:
            continue
        if W[a1, b2] >= 0.01 or W[a2, b1] >= 0.01:
            continue
        W[a1, b1] = 0; W[b1, a1] = 0
        W[a2, b2] = 0; W[b2, a2] = 0
        nw1 = rng.uniform(wmin, wmax); nw2 = rng.uniform(wmin, wmax)
        W[a1, b2] = nw1; W[b2, a1] = nw1
        W[a2, b1] = nw2; W[b1, a2] = nw2
        nz = np.argwhere(np.triu(W > 0.01, 1))
        done += 1
    return W

def spec_reldist(W0, W):
    l0 = np.linalg.eigvalsh(W0); l1 = np.linalg.eigvalsh(W)
    return float(np.abs(l1 - l0).max() / max(np.abs(l0).max(), 1e-9))
# ------------------------------------------------------------------------

def mixed_traces(W, kmax=4):
    L = lap(W)
    D = np.diag(W.sum(1))
    out, P = [], np.eye(N)
    for _ in range(kmax):
        P = P @ L
        out.append(float(np.trace(P @ D)))
    return out

def feats(base, arm):
    d0, d1 = base.sum(1), arm.sum(1)
    dl = float(np.linalg.norm(d0 - d1))
    dd = float(np.linalg.norm(np.sort(d0) - np.sort(d1)))
    q = max(dl * dl - dd * dd, 0.0)
    norm = float(np.linalg.norm(d0)) ** 2
    m0, m1 = mixed_traces(base), mixed_traces(arm)
    return dict(D_labeled=dl, D_distribution=dd, Q_placement=q,
                Q_norm=q / max(norm, 1e-12),
                dm1=abs(m0[0] - m1[0]), dm2=abs(m0[1] - m1[1]),
                dm3=abs(m0[2] - m1[2]), dm4=abs(m0[3] - m1[3]))

def spearman(x, y):
    def ranks(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1
            i = j + 1
        return r
    rx, ry = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    sx, sy = rx.std(), ry.std()
    if sx < 1e-12 or sy < 1e-12:
        return 0.0
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))

def perm_p(x, y, n_perm, seed):
    rng = np.random.RandomState(seed)
    x = np.asarray(x, float); y = np.asarray(y, float)
    obs = abs(spearman(x, y))
    cnt = 0
    for _ in range(n_perm):
        if abs(spearman(x, rng.permutation(y))) >= obs - 1e-12:
            cnt += 1
    return (cnt + 1) / (n_perm + 1)

d10b = json.load(open(os.path.join(OUT, "d10b_relational.json")))
d10c = json.load(open(os.path.join(OUT, "d10c_carrier.json")))
z = np.load(os.path.join(OUT, "d10b_artifacts.npz"))
gated = sorted([int(s) for s, p in d10b["pairs"].items() if p["gate_pass"]])
log(f"D12A gated pairs: {gated}")

instances = []
r0_ok = True
for seed in gated:
    W0 = z[f"W0_{seed}"]; WA = z[f"WA_{seed}"]; WB = z[f"WB_{seed}"]
    arch = d10c["pairs"][str(seed)]
    WA_S = rewire_delta_min(WA, np.random.RandomState(seed + 81))
    WA_E, _ = rewire_edge_exact_scramble(WA, np.random.RandomState(seed + 91))
    WB_E, _ = rewire_edge_exact_scramble(WB, np.random.RandomState(seed + 92))
    WA_N = rewire_null(WA, np.random.RandomState(seed + 101))
    for key, base, arm, ratio in [
        ("S_A", WA, WA_S, arch["ratio_S_A"]),
        ("E_A", WA, WA_E, arch["ratio_E_A"]),
        ("E_B", WB, WB_E, arch["ratio_E_B"]),
        ("N_A", WA, WA_N, arch["ratio_N_A"]),
    ]:
        f = feats(base, arm)
        f.update(seed=seed, arm=key, damage=1.0 - ratio,
                 spec=round(spec_reldist(base, arm), 4))
        instances.append(f)
        log(json.dumps(f))
    for nm, w, wS in [("spec_S", WA, WA_S), ("spec_E", WA, WA_E), ("spec_N", WA, WA_N)]:
        got = round(spec_reldist(w, wS), 4)
        if got != arch[nm]:
            r0_ok = False
            log(f"R0 FAIL {seed} {nm}: recomputed {got} != archived {arch[nm]}")
log(f"R0 (exact round-4 match on 15 spec values): {'PASS' if r0_ok else 'FAIL -> VOID'}")
if not r0_ok:
    verdict = "D12A_VOID_R0"
else:
    Q = [i["Q_norm"] for i in instances]; dmg = [i["damage"] for i in instances]
    rho_all = spearman(Q, dmg)
    p_all = perm_p(Q, dmg, PERM_N, PERM_SEED)
    eQ = [i["Q_norm"] for i in instances if i["arm"].startswith("E")]
    ed = [i["damage"] for i in instances if i["arm"].startswith("E")]
    rho_E = spearman(eQ, ed)
    log(f"P1: rho(Q,damage) n={len(Q)} = {rho_all:.4f}, perm p = {p_all:.5f}; E-only rho = {rho_E:.4f}")
    if rho_all >= 0.6 and p_all <= 0.05 and rho_E >= 0.5:
        p1 = "ESTABLISHED"
    elif rho_all < 0.4 or p_all > 0.2:
        p1 = "NOT_SUPPORTED"
    else:
        p1 = "INCONCLUSIVE"
    # P1b: does the E arm preserve the sorted degree vector?
    e_dd = [(i["seed"], i["arm"], i["D_distribution"], i["D_labeled"]) for i in instances if i["arm"].startswith("E")]
    dist_preserved = all(dd <= 1e-9 * max(dl, 1e-12) for _, _, dd, dl in e_dd)
    for s, a, dd, dl in e_dd:
        log(f"P1b {s} {a}: D_distribution={dd:.6g} D_labeled={dl:.6g}")
    log(f"P1b: E-arms distribution-preserving: {dist_preserved}")
    # P2 exploratory
    p2 = {}
    for feat in ["dm1", "dm2", "dm3", "dm4", "spec", "D_labeled", "D_distribution"]:
        p2[feat] = round(spearman([i[feat] for i in instances], dmg), 4)
        log(f"P2 exploratory: rho(damage, {feat}) = {p2[feat]}")
    verdict = f"D12A_P1_{p1}"

summary = dict(n_pairs=len(gated), n_instances=len(instances), r0_pass=r0_ok,
               verdict=verdict)
log("SUMMARY " + json.dumps(summary))
with open(os.path.join(OUT, "d12a_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "d12a_placement.json"), "w") as f:
    json.dump({"summary": summary, "instances": instances}, f, indent=1)
