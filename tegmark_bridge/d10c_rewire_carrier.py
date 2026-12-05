"""D10c — which coarse feature carries D10b relational competency?

Zero re-development: loads archived D10b substrates (WA/WB) and frozen
learner biases from d10b_artifacts.npz; re-derives ETA/TARGET exactly as
D10b. Evaluation is deterministic greedy (as D10b), so own-score
denominators reproduce D10b values.

Three registered rewire arms per gated pair, matched denominators:
  S  delta-min degree-preserving swap (D10b arm, reproduced as internal
     consistency check; weighted degrees exact, adjacency changed).
  E  EDGE-EXACT WEIGHT SCRAMBLE: swap weights between existing edges
     (adjacency and global weight multiset exact; per-node weighted
     degree placement scrambled).
  N  NULL rewire: random 2-swaps with fresh weights -> scrambles
     degrees AND weight multiset AND adjacency (instrument floor).

Verdict ladder (pre-registered):
  ratio_N >= 0.80                      -> D10C_INSTRUMENT_NULL (floor too weak)
  ratio_S >= 0.80 and ratio_E >= 0.80  -> D10C_ADJACENCY_INSENSITIVE_BOTH_HOLD
  ratio_S >= 0.80 and ratio_E <  0.80  -> D10C_DEGREE_PLACEMENT_CARRIER
  ratio_S <  0.80                      -> D10C_S_ARM_REPRODUCED_AS_NULL
                                          (contradicts D10b; investigate)
Reported: spectral rel-dist of each rewired substrate (descriptive only).
Smoke knob: D10C_LIMIT=<n> restricts to first n gated pairs (never scored).
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tegmark_bridge", "outputs")
N = 24
EP = 100
EVAL_EP = int(os.environ.get("D10C_EVAL_EP", 10))
DECAY = 0.80
HOLD = 0.80

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)

def lap(W):
    return np.diag(W.sum(1)) - W

def step_x(x, L):
    x = DECAY * (x - ETA * (L @ x))
    return np.clip(x, -5.0, 5.0)

def evaluate(b, W, r_t):
    L = lap(W)
    Cs = []
    for _ in range(EVAL_EP):
        x = np.zeros(N)
        rs = []
        for t in range(EP):
            z = b.copy()
            z[r_t] = -1e9
            a = int(np.argmax(z))
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            rs.append(max(x[r_t], 0.0))
        Cs.append(float(np.mean(rs)))
    return float(np.mean(Cs))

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

d10b = json.load(open(os.path.join(OUT, "d10b_relational.json")))
z = np.load(os.path.join(OUT, "d10b_artifacts.npz"))
gated = [s for s, p in d10b["pairs"].items() if p["gate_pass"]]
gated.sort(key=int)
lim = int(os.environ.get("D10C_LIMIT", len(gated)))
if lim < len(gated):
    log(f"SMOKE mode: first {lim} gated pairs only, never scored")
    gated = gated[:lim]

log(f"D10C gated pairs: {gated}")
ratios = {"S": [], "E": [], "N": []}
per_pair = {}
for seed_s in gated:
    seed = int(seed_s)
    W0 = z[f"W0_{seed}"]; WA = z[f"WA_{seed}"]; WB = z[f"WB_{seed}"]
    eta = 1.0 / max(float(W0.sum(1).max()), 1e-9)
    global ETA
    ETA = eta
    r_t = (seed * 7 + 3) % N
    bA = [z[f"piA{i}_{seed}_b"] for i in range(3)]
    bB = [z[f"piB{i}_{seed}_b"] for i in range(3)]
    ownA = np.mean([evaluate(b, WA, r_t) for b in bA])
    ownB = np.mean([evaluate(b, WB, r_t) for b in bB])
    entry = {}
    # arm S reproduce (D10b exact rng usage)
    WA_S = rewire_delta_min(WA, np.random.RandomState(seed + 81))
    rS = float(np.mean([evaluate(b, WA_S, r_t) for b in bA]) / max(ownA, 1e-9))
    # arm E edge-exact weight scramble
    WA_E, drel_E = rewire_edge_exact_scramble(WA, np.random.RandomState(seed + 91))
    rE = float(np.mean([evaluate(b, WA_E, r_t) for b in bA]) / max(ownA, 1e-9))
    WB_E, drel_EB = rewire_edge_exact_scramble(WB, np.random.RandomState(seed + 92))
    rEB = float(np.mean([evaluate(b, WB_E, r_t) for b in bB]) / max(ownB, 1e-9))
    # arm N null floor
    WA_N = rewire_null(WA, np.random.RandomState(seed + 101))
    rN = float(np.mean([evaluate(b, WA_N, r_t) for b in bA]) / max(ownA, 1e-9))
    entry = dict(seed=seed,
                 own_A=round(float(ownA), 4), own_B=round(float(ownB), 4),
                 ratio_S_A=round(rS, 4), ratio_E_A=round(rE, 4),
                 ratio_E_B=round(rEB, 4), ratio_N_A=round(rN, 4),
                 deg_rel_E=round(drel_E, 4),
                 spec_S=round(spec_reldist(WA, WA_S), 4),
                 spec_E=round(spec_reldist(WA, WA_E), 4),
                 spec_N=round(spec_reldist(WA, WA_N), 4))
    per_pair[seed] = entry
    ratios["S"].append(rS); ratios["E"].append(min(rE, rEB)); ratios["N"].append(rN)
    log("pair " + json.dumps(entry))

mS = float(np.mean(ratios["S"])); mE = float(np.mean(ratios["E"])); mN = float(np.mean(ratios["N"]))
if mN >= HOLD:
    verdict = "D10C_INSTRUMENT_NULL"
elif mS >= HOLD and mE >= HOLD:
    verdict = "D10C_ADJACENCY_INSENSITIVE_BOTH_HOLD"
elif mS >= HOLD and mE < HOLD:
    verdict = "D10C_DEGREE_PLACEMENT_CARRIER"
else:
    verdict = "D10C_S_ARM_REPRODUCED_AS_NULL"
summary = dict(n=len(gated), mean_ratio_S=round(mS, 4), mean_ratio_E=round(mE, 4),
               mean_ratio_N=round(mN, 4), hold=HOLD, verdict=verdict)
log("SUMMARY " + json.dumps(summary))
log("D10C_EXIT 0")

with open(os.path.join(OUT, "d10c_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "d10c_carrier.json"), "w") as f:
    json.dump({"summary": summary, "pairs": per_pair}, f, indent=1)
