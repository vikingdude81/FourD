"""D11 — persistence: does frozen competency survive DEEP substrate
turnover while the bearer keeps working?

Zero re-development: loads archived D10b substrates (WA/WB) and frozen
learner biases from d10b_artifacts.npz; eta/target per-pair exactly as
D10b/D10c; own-score denominators reproduce D10b (same greedy evaluate).

DESIGN HISTORY (registered amendments, smoke-only, never scored):
 v1 node-replacement turnover failed two ways in smoke: (a) partner-side
 weight inflation means final weighted degrees are NOT preserved
 (deg_rel ~0.60), so it is not a degree-preserving instrument; (b) it
 collapsed competency at f=0.25, faster than the scramble arm. Density
 probe: developed substrates have mean degree 12.8-16.2 / 23. Probe of
 the D10b/D10c S arm showed its support turnover was only 0.016-0.142:
 D10b's "rewire-survive" was SHALLOW turnover. D11 v2 therefore deepens
 the exact instrument rather than inventing a new one.

TURNOVER MECHANISM (exact weighted-degree preserving): repeated delta-min
2-swaps (identical to D10b B3 / D10c S arm verbatim loop), run at
escalating depth: attempt budget 3*r*m0 at stages r = 1, 8, 64, 512
(m0 = initial support size; r=1 = exactly the D10b budget 3*m0).
Weighted-degree deviation asserted < 1e-9 after every stage.
INSTRUMENT LIMIT (probe, registered): support turnover saturates at
0.04-0.16 on these dense substrates regardless of budget (few free
non-adjacent slots under exact degree preservation); sparsification was
tried and rejected (competency of 9805 collapses in the sparse regime).
Depth is therefore measured as CHURN = valid swaps / m0 (edge-weight
relocations per support edge), gated below; sup_turn is descriptive.

Arms (per gated pair; body A primary, body B for X symmetry):
  T-DEV  bearer at work: before each swap stage, development runs under
         the frozen policy's own greedy routine (mixture bias):
         W += BETA_H*outer(x,x) - DECAY_W*W, clip [0,W_CLIP],
         DEV_T=5 episodes (500 steps) per stage; total development budget
         2000 steps = D10b lifetime development.
  T-NO   turnover only (no development). Stage r=1 uses rng seed+81,
         reproducing the D10b S arm EXACTLY (consistency gate R3b).
  T-X    matched-count destroyer: same stage budgets, but whole edge
         weights relocated to new non-adjacent partners WITHOUT degree
         compensation (degrees and multisets broken).

Ratios at r = 1, 8, 64, 512 against the unchanged D10b own denominators.

Locked gates (final stage r=512, means over gated pairs):
  R3a INSTRUMENT-DEPTH    mean churn(T-NO, r=512) >= 1.0
                          (>= one full average relocation of every
                          support edge's weight)
  R3b INSTRUMENT-REPRO    |ratio(T-NO, r=1) - d10b stored rew_ratio_match|
                          <= 0.001 for every gated pair
  R1  PERSISTENCE         mean ratio(T-DEV, r=512) >= 0.80
  R2  CARRIER-DEPENDENCE  mean ratio(T-X,   r=512) <  0.80
Verdict ladder (R3 checked first):
  not R3a or not R3b              -> D11_INSTRUMENT_NULL_TURNOVER
  R1 and R2                       -> D11_PERSISTENCE_DEGREE_LOCKED
  not R1                          -> D11_NULL_TURNOVER
  R1 and not R2                   -> D11_TURNOVER_INSENSITIVE
Descriptive only: trajectories over r, sup_turn per stage/arm, deg_rel,
spectral rel-dist (expect continued mis-ranking per D10c).
Smoke knob: D11_LIMIT=<n> (first n gated pairs; never scored).
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tegmark_bridge", "outputs")
N = 24
EP = 100
EVAL_EP = int(os.environ.get("D11_EVAL_EP", 10))
DECAY = 0.80
HOLD = 0.80
BETA_H = 0.0002
DECAY_W = 0.0005
W_CLIP = 4.0
DEV_T = int(os.environ.get("D11_DEV_T", 5))
R_STAGES = [1, 8, 64, 512]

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

def deep_swap(W, budget, rng):
    """delta-min 2-swaps (D10b B3 mechanism verbatim), exact weighted-
    degree preservation, asserted. Returns (W, valid_swaps)."""
    deg0 = W.sum(1).copy()
    valid = 0
    for _ in range(budget):
        nz = np.argwhere(np.triu(W > 0.01, 1))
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
        valid += 1
    assert np.max(np.abs(W.sum(1) - deg0)) < 1e-9
    return W, valid

def deep_move(W, budget, rng):
    """Matched-count degree-breaking destroyer: move whole edge weights to
    new non-adjacent partners without compensation."""
    valid = 0
    for _ in range(budget):
        nz = np.argwhere(np.triu(W > 0.01, 1))
        if len(nz) < 1:
            break
        (a, b) = nz[rng.randint(len(nz))]
        w = W[a, b]
        cand = [m for m in range(N) if m != a and m != b
                and W[a, m] < 0.01 and W[b, m] < 0.01]
        if not cand:
            continue
        m = cand[rng.randint(len(cand))]
        W[a, b] = 0.0; W[b, a] = 0.0
        W[a, m] += w; W[m, a] += w
        valid += 1
    return W, valid

def dev_block(W, b_mix, r_t):
    """Development driven by the bearer's own greedy routine."""
    for _ in range(DEV_T):
        L = lap(W)
        x = np.zeros(N)
        for t in range(EP):
            z = b_mix.copy()
            z[r_t] = -1e9
            a = int(np.argmax(z))
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            W = W + BETA_H * np.outer(x, x) - DECAY_W * W
            W = np.clip(W, 0.0, W_CLIP)
    return W

def support(W):
    return set(map(tuple, np.argwhere(np.triu(W > 0.01, 1))))

def spec_reldist(W0, W):
    l0 = np.linalg.eigvalsh(W0); l1 = np.linalg.eigvalsh(W)
    return float(np.abs(l1 - l0).max() / max(np.abs(l0).max(), 1e-9))

d10b = json.load(open(os.path.join(OUT, "d10b_relational.json")))
z = np.load(os.path.join(OUT, "d10b_artifacts.npz"))
gated = [s for s, p in d10b["pairs"].items() if p["gate_pass"]]
gated.sort(key=int)
lim = int(os.environ.get("D11_LIMIT", len(gated)))
if lim < len(gated):
    log(f"SMOKE mode: first {lim} gated pairs only, never scored")
    gated = gated[:lim]

log(f"D11 gated pairs: {gated}")
per_pair = {}
final = {"DEV": [], "NO": [], "X": []}
repro_ok = True
for seed_s in gated:
    seed = int(seed_s)
    W0 = z[f"W0_{seed}"]; WA = z[f"WA_{seed}"]; WB = z[f"WB_{seed}"]
    ETA = 1.0 / max(float(W0.sum(1).max()), 1e-9)
    r_t = (seed * 7 + 3) % N
    bA = [z[f"piA{i}_{seed}_b"] for i in range(3)]
    bB = [z[f"piB{i}_{seed}_b"] for i in range(3)]
    b_mix = np.mean(bA, axis=0)
    ownA = np.mean([evaluate(b, WA, r_t) for b in bA])
    ownB = np.mean([evaluate(b, WB, r_t) for b in bB])
    m0 = len(support(WA))
    S0 = support(WA)
    deg0 = WA.sum(1).copy()

    traj = {}
    finals = {}
    suptraj = {}
    churntraj = {}
    for arm in ("DEV", "NO", "X"):
        Wc = WA.copy()
        rng = np.random.RandomState(seed + 81 if arm == "NO" else
                                    (seed + 91 if arm == "X" else seed + 111))
        vals = []
        sturn = []
        churn = []
        cum = 0
        for si, r in enumerate(R_STAGES):
            if arm == "DEV":
                Wc = dev_block(Wc, b_mix, r_t)
            if arm == "X":
                Wc, v = deep_move(Wc, 3 * r * m0, rng)
            else:
                Wc, v = deep_swap(Wc, 3 * r * m0, rng)
            cum += v
            churn.append(round(cum / m0, 3))
            score = float(np.mean([evaluate(b, Wc, r_t) for b in bA]))
            vals.append(round(score / max(ownA, 1e-9), 4))
            sturn.append(round(1.0 - len(S0 & support(Wc)) / max(len(S0), 1), 4))
        traj[arm] = vals
        suptraj[arm] = sturn
        churntraj[arm] = churn
        finals[arm] = Wc
        final[arm].append(vals[-1])
    repro = abs(traj["NO"][0] - float(d10b["pairs"][seed_s]["rew_ratio_match"]))
    if repro > 0.001:
        repro_ok = False

    # body B X symmetry
    WXB, _vB = deep_move(WB.copy(), 3 * 512 * len(support(WB)),
                         np.random.RandomState(seed + 124))
    rXB = float(np.mean([evaluate(b, WXB, r_t) for b in bB]) / max(ownB, 1e-9))

    Wdev, Wno, Wx = finals["DEV"], finals["NO"], finals["X"]
    def drel(Wm):
        return round(float(np.abs(Wm.sum(1) - deg0).sum() / max(deg0.sum(), 1e-9)), 4)
    entry = dict(seed=seed,
                 own_A=round(float(ownA), 4), own_B=round(float(ownB), 4),
                 traj_DEV=traj["DEV"], traj_NO=traj["NO"], traj_X=traj["X"],
                 suptraj_NO=suptraj["NO"], suptraj_X=suptraj["X"],
                 churn_NO=churntraj["NO"], churn_X=churntraj["X"],
                 repro_dev=round(repro, 5),
                 ratio_X_B=round(rXB, 4),
                 deg_DEV=drel(Wdev), deg_NO=drel(Wno), deg_X=drel(Wx),
                 spec_DEV=round(spec_reldist(WA, Wdev), 4),
                 spec_NO=round(spec_reldist(WA, Wno), 4),
                 spec_X=round(spec_reldist(WA, Wx), 4))
    entry["ratio_X_final"] = round(min(traj["X"][-1], rXB), 4)
    final["X"][-1] = entry["ratio_X_final"]
    per_pair[seed] = entry
    log("pair " + json.dumps(entry))

mDEV = float(np.mean(final["DEV"])); mNO = float(np.mean(final["NO"]))
mX = float(np.mean(final["X"]))
mCH = float(np.mean([per_pair[s]["churn_NO"][-1] for s in per_pair]))
R3a = mCH >= 1.0
R3b = repro_ok
R1 = mDEV >= HOLD
R2 = mX < HOLD
if not (R3a and R3b):
    verdict = "D11_INSTRUMENT_NULL_TURNOVER"
elif R1 and R2:
    verdict = "D11_PERSISTENCE_DEGREE_LOCKED"
elif not R1:
    verdict = "D11_NULL_TURNOVER"
else:
    verdict = "D11_TURNOVER_INSENSITIVE"
summary = dict(n=len(gated), r_stages=R_STAGES,
               mean_final_DEV=round(mDEV, 4), mean_final_NO=round(mNO, 4),
               mean_final_X=round(mX, 4),
               mean_churn_NO_final=round(mCH, 4),
               R3a_depth=bool(R3a), R3b_repro=bool(R3b),
               R1_persistence=bool(R1), R2_carrier_dependence=bool(R2),
               hold=HOLD, verdict=verdict)
log("SUMMARY " + json.dumps(summary))
log("D11_EXIT 0")

with open(os.path.join(OUT, "d11_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "d11_turnover.json"), "w") as f:
    json.dump({"summary": summary, "pairs": per_pair}, f, indent=1)
