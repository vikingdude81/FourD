"""D10b — oracle-gated task-based relational developmental identity.

Fork of D10 (d10_relational_task.py) with exactly three registered
deltas, each motivated by the D10 retrospective oracle (RESULTS §5.59):

B1 PRE-TASK NECESSITY GATE: before any bearer training, the stationary
   action value of every permitted injection action is enumerated on
   each developed substrate (identical to the §5.59 retro instrument).
   A pair enters the relational test only if the lesion FLIPPED the
   optimal action AND the oracle own-vs-crossed advantage
   (max_a J_A + max_a J_B - max_a J_B(a) - max_b J_A(b))/2 >= GATE_ADV.
   Pairs failing the gate are logged and excluded from R1 (they are
   structural-escape or weak-necessity pairs, per §5.59).
B2 MULTI-LEARNER + EPSILON-GREEDY: 3 learners per body with distinct
   learner seeds; training samples epsilon-greedy (eps=0.25) to escape
   the shared-action lock-in observed on 9805; competency averages over
   learners.
B3 DELTA-MIN DEGREE-PRESERVING REWIRE + MATCHED RATIOS: 2-swap
   transfers delta=min(w1,w2) on both edges (weighted degrees exact);
   rewire ratio uses matched per-body denominators.

Everything else (geometry, development, lesion, task, learner class,
softmax-REINFORCE bias-only update, frozen greedy evaluation) is
identical to D10. Smoke knobs: D10B_DEV, D10B_EPISODES, D10B_EVAL_EP;
smoke runs are never scored.
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tegmark_bridge", "outputs")
os.makedirs(OUT, exist_ok=True)

N = 24
DEV = int(os.environ.get("D10B_DEV", 2000))
EP = 100
EPISODES = int(os.environ.get("D10B_EPISODES", 300))
EVAL_EP = int(os.environ.get("D10B_EVAL_EP", 10))
DECAY = 0.80
BETA_H = 0.0002
DECAY_W = 0.0005
W_CLIP = 4.0
W0_P = 0.15
LES_LO, LES_HI = 0.3, 3.0
LES_SUPPORT = 0.01
EPS_G = 0.25
LR = 0.2

# ---------------- thresholds (pre-registered) ----------------
GATE_ADV = 0.08            # B1: oracle advantage floor for pair entry
MIN_GATED = 3              # B1: need >=3 gated pairs to score R1
Z1_INFORMED_MIN = 0.12
Z1B_GENERIC_MAX = 0.55
Z2_TV_MIN = 0.15
CARRIER_DW_MIN = 0.05
CARRIER_RATIO_MIN = 2.0
R1_MARGIN = 0.08
REWIRED_SURVIVE = 0.80     # matched ratio: below -> not degree-mediated

log_lines = []
def log(msg):
    print(msg, flush=True)
    log_lines.append(msg)

def make_W0(rng):
    A = (rng.random((N, N)) < W0_P)
    A = np.triu(A, 1)
    A = A + A.T
    W = A.astype(float)
    w = rng.uniform(0.5, 1.5, (N, N))
    w = np.triu(w, 1); w = w + w.T
    return W * w

def lap(W):
    return np.diag(W.sum(1)) - W

def step_x(x, L):
    x = DECAY * (x - ETA * (L @ x))
    return np.clip(x, -5.0, 5.0)

def develop(W0, rng_pair, lesional, eta, target):
    W = W0.copy()
    L = lap(W)
    x = np.zeros(N)
    drives = rng_pair.randint(0, N, DEV).tolist()
    tail_std = []
    for t in range(DEV):
        k = drives[t]
        x = step_x(x, L)
        x[k] += 1.0
        x = np.clip(x, -5.0, 5.0)
        W = W + BETA_H * np.outer(x, x) - DECAY_W * W
        if lesional and t == int(0.4 * DEV):
            supp = np.where(W[target] > LES_SUPPORT)[0]
            supp = supp[supp != target]
            ring = set(supp.tolist())
            for k in list(supp):
                ring.update(np.where(W[k] > LES_SUPPORT)[0].tolist())
            ring.discard(target)
            ring = np.array(sorted(ring))
            ii = np.triu_indices(len(ring), 1)
            a1 = ring[ii[0]].astype(np.intp) if len(ring) else np.array([], dtype=np.intp)
            b1 = ring[ii[1]].astype(np.intp) if len(ring) else np.array([], dtype=np.intp)
            f1 = LES_LO + (LES_HI - LES_LO) * rng_pair.random(len(a1))
            W[a1, b1] *= f1; W[b1, a1] *= f1
            f2 = LES_LO + (LES_HI - LES_LO) * rng_pair.random(len(supp))
            W[target, supp] *= f2; W[supp, target] *= f2
        W = np.clip(W, 0.0, W_CLIP)
        L = lap(W)
        if t >= DEV - 500:
            tail_std.append(float(np.std(x)))
    liv = float(np.mean(tail_std)) if tail_std else 0.0
    return W, liv

def stationary_value(W, a, r):
    """Deterministic replay of always-inject a (same loop as evaluate)."""
    L = lap(W)
    x = np.zeros(N)
    rs = []
    for t in range(EP):
        x = step_x(x, L)
        x[a] += 1.0
        x = np.clip(x, -5.0, 5.0)
        rs.append(max(x[r], 0.0))
    return float(np.mean(rs))

def oracle(WA, WB, r):
    acts = [a for a in range(N) if a != r]
    JA = np.array([stationary_value(WA, a, r) for a in acts])
    JB = np.array([stationary_value(WB, a, r) for a in acts])
    iA, iB = int(np.argmax(JA)), int(np.argmax(JB))
    ish = int(np.argmax((JA + JB) / 2))
    G = float((JA[iA] + JB[iB] - JA[ish] - JB[ish]) / 2)
    adv = float((JA[iA] + JB[iB] - JA[iB] - JB[iA]) / 2)
    return acts, JA, JB, acts[iA], acts[iB], acts[ish], G, adv

def informed(W, r, rng, ep=10, horizon=3):
    L = lap(W)
    Cs, hists = [], np.zeros(N)
    for _ in range(ep):
        x = np.zeros(N)
        rs = []
        for t in range(EP):
            cand = np.tile(x, (N, 1))
            cand[np.arange(N), np.arange(N)] += 1.0
            for _ in range(horizon):
                cand = step_x(cand, L)
            sc = cand[:, r]
            sc[r] = -1e9
            a = int(np.argmax(sc))
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            hists[a] += 1
            rs.append(max(x[r], 0.0))
        Cs.append(float(np.mean(rs)))
    hist = hists / hists.sum()
    return float(np.mean(Cs)), hist

def generic(W, r, kind):
    L = lap(W)
    Cs = []
    for _ in range(3):
        x = np.zeros(N)
        rs = []
        for t in range(EP):
            if kind == "fixed":
                a = SRC
            elif kind == "round":
                a = RR[t % len(RR)]
            else:
                a = int(np.argmax(np.where(np.arange(N) == r, -1e9, x)))
            if a == r:
                a = RR[0]
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            rs.append(max(x[r], 0.0))
        Cs.append(float(np.mean(rs)))
    return float(np.mean(Cs))

def train_policy(W, seed, episodes=EPISODES, lr=LR):
    """Softmax bandit over stationary actions, bias-only update,
    B2 epsilon-greedy behaviour mixture during training."""
    rng = np.random.RandomState(seed)
    b = np.zeros(N)
    L = lap(W)
    r_t = TARGET[0]
    Gs = []
    for ep in range(episodes):
        z = b.copy()
        z[r_t] = -1e9
        z -= z.max()
        p = np.exp(z); p[r_t] = 0.0; p /= p.sum()
        if rng.random() < EPS_G:
            valid = [a for a in range(N) if a != r_t]
            a = int(rng.choice(valid))
        else:
            a = int(rng.choice(N, p=p))
        p_beh = (1.0 - EPS_G) * p
        p_beh[r_t] = 0.0
        valid_n = N - 1
        for v in range(N):
            if v != r_t:
                p_beh[v] += EPS_G / valid_n
        x = np.zeros(N)
        rs = []
        for t in range(EP):
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            rs.append(max(x[r_t], 0.0))
        G = float(np.mean(rs))
        Gs.append(G)
        bl = float(np.mean(Gs))
        e = np.zeros(N); e[a] = 1.0
        b += lr * (G - bl) * (e - p_beh)
    return np.zeros((N, N)), b

def evaluate(theta_b, W, rng, ep=EVAL_EP):
    theta, b = theta_b
    L = lap(W)
    r_t = TARGET[0]
    Cs = []
    for _ in range(ep):
        x = np.zeros(N)
        rs = []
        for t in range(EP):
            O = np.clip(x, -5.0, 5.0) / 5.0
            z = O @ theta + b
            z[r_t] = -1e9
            a = int(np.argmax(z))
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            rs.append(max(x[r_t], 0.0))
        Cs.append(float(np.mean(rs)))
    return float(np.mean(Cs))

def rewire(W, rng):
    """B3 delta-min weighted 2-swap: transfer delta=min(w1,w2) from
    each of two support edges onto two diffuse pairs. Weighted degrees
    preserved exactly."""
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
    assert np.max(np.abs(W.sum(1) - deg0)) < 1e-9, "delta-min rewire broke degrees"
    return W

results = {}
archive = {}
SEEDS = list(range(9801, 9811))
log(f"D10B N={N} DEV={DEV} EPISODES={EPISODES} EVAL_EP={EVAL_EP} eps={EPS_G} lr={LR}")

for si, seed in enumerate(SEEDS):
    rng_pair = np.random.RandomState(seed)
    W0 = make_W0(rng_pair)
    global ETA
    ETA = 1.0 / max(float(W0.sum(1).max()), 1e-9)
    global TARGET
    TARGET = [(seed * 7 + 3) % N]
    if int((W0[TARGET[0]] > 0.01).sum()) < 2:
        log(f"pair {seed} culled: goal support degree < 2")
        continue
    WA, livA = develop(W0, np.random.RandomState(seed + 11), False, ETA, TARGET[0])
    WB, livB = develop(W0, np.random.RandomState(seed + 11), True, ETA, TARGET[0])
    WC, livC = develop(W0, np.random.RandomState(seed + 21), False, ETA, TARGET[0])
    dW = float(np.abs(WA - WB).sum() / max(np.abs(W0).sum(), 1e-9))
    dW_ctrl = float(np.abs(WA - WC).sum() / max(np.abs(W0).sum(), 1e-9))
    degs = W0.sum(1).copy()
    degs[TARGET[0]] = -1.0
    global SRC
    SRC = int(np.argmax(degs))
    global RR
    RR = [int(k) for k in np.argsort(degs)[::-1][:8]]

    # ---- B1 pre-task oracle gate (BEFORE any bearer training) ----
    acts, JA, JB, argA, argB, argS, G_or, adv = oracle(WA, WB, TARGET[0])
    flipped = argA != argB
    gate_pass = bool(flipped and adv >= GATE_ADV)
    log(f"gate {seed}: argA={argA} argB={argB} flipped={flipped} "
        f"G_oracle={round(G_or, 4)} oracle_adv={round(adv, 4)} PASS={gate_pass}")

    infA, hA = informed(WA, TARGET[0], np.random.RandomState(seed + 31))
    infB, hB = informed(WB, TARGET[0], np.random.RandomState(seed + 31))
    tv = float(0.5 * np.abs(hA - hB).sum())
    gens = [(generic(WA, TARGET[0], k) + generic(WB, TARGET[0], k)) / 2.0
            for k in ("fixed", "round", "greedy")]

    # ---- B2 three learners per body ----
    piA = [train_policy(WA, seed + 41 + i) for i in range(3)]
    piB = [train_policy(WB, seed + 51 + i) for i in range(3)]
    piA2 = train_policy(WA, seed + 61)   # independent same-substrate control
    piU = (np.zeros((N, N)), np.zeros(N))
    rngE = np.random.RandomState(seed + 71)
    ownA = [evaluate(p, WA, rngE) for p in piA]
    ownB = [evaluate(p, WB, rngE) for p in piB]
    crossA = [evaluate(p, WB, rngE) for p in piA]
    crossB = [evaluate(p, WA, rngE) for p in piB]
    cUA = evaluate(piU, WA, rngE); cUB = evaluate(piU, WB, rngE)
    # B3 matched rewire ratio on body A
    WA_rw = rewire(WA, np.random.RandomState(seed + 81))
    rwA = [evaluate(p, WA_rw, rngE) for p in piA]
    rew_ratio_pair = float(np.mean(rwA) / max(np.mean(ownA), 1e-9))
    cA2A = evaluate(piA2, WA, rngE)
    actionsA = [int(np.argmax(np.where(np.arange(N) == TARGET[0], -1e9, p[1]))) for p in piA]
    actionsB = [int(np.argmax(np.where(np.arange(N) == TARGET[0], -1e9, p[1]))) for p in piB]

    def rel(p, q):
        return float(np.abs(p - q).sum() / max(np.abs(p).sum() + np.abs(q).sum(), 1e-9))
    pol_cross = float(np.mean([rel(pa[1], pb[1]) for pa in piA for pb in piB]))
    pol_same = float(np.mean([rel(piA[i][1], piA[j][1]) for i in range(3) for j in range(i + 1, 3)]))

    entry = dict(seed=seed, gate_pass=gate_pass, flipped=flipped,
                 argA=argA, argB=argB, argS=argS,
                 G_oracle=round(G_or, 4), oracle_adv=round(adv, 4),
                 learner_actions_A=actionsA, learner_actions_B=actionsB,
                 liv=(round(livA, 4), round(livB, 4), round(livC, 4)),
                 dW=round(dW, 4), dW_ctrl=round(dW_ctrl, 4),
                 informed=(round(infA, 4), round(infB, 4)), tv=round(tv, 4),
                 generic=[round(g, 4) for g in gens],
                 own_A=[round(v, 4) for v in ownA], own_B=[round(v, 4) for v in ownB],
                 crossed_A=[round(v, 4) for v in crossA], crossed_B=[round(v, 4) for v in crossB],
                 untrained=(round(cUA, 4), round(cUB, 4)),
                 rew_ratio_match=round(rew_ratio_pair, 4),
                 indep_own=round(cA2A, 4),
                 policy_dist_cross=round(pol_cross, 4),
                 policy_dist_same=round(pol_same, 4))
    results[seed] = entry
    log(f"body {seed}: " + json.dumps(entry))
    archive[f"W0_{seed}"] = W0
    archive[f"WA_{seed}"] = WA
    archive[f"WB_{seed}"] = WB
    for i in range(3):
        archive[f"piA{i}_{seed}_b"] = piA[i][1]
        archive[f"piB{i}_{seed}_b"] = piB[i][1]
    archive[f"piA2_{seed}_b"] = piA2[1]

pairs = list(results.values())
gated = [p for p in pairs if p["gate_pass"]]
log(f"gated pairs: {len(gated)}/{len(pairs)} (need >= {MIN_GATED})")

def pm(p, key):
    return float(np.mean(p[key]))

carrier = all(p["dW"] >= CARRIER_DW_MIN
              and p["dW"] >= CARRIER_RATIO_MIN * max(p["dW_ctrl"], 1e-9)
              and min(p["liv"]) > 0.05 for p in pairs)
inf_mean = float(np.mean([pm(p, "informed") for p in pairs]))
gen_mean = float(np.mean([pm(p, "generic") for p in pairs]))
tv_mean = float(np.mean([p["tv"] for p in pairs]))
Z1 = inf_mean >= Z1_INFORMED_MIN
Z1b = gen_mean <= Z1B_GENERIC_MAX * inf_mean
Z2 = tv_mean >= Z2_TV_MIN

if len(gated) >= MIN_GATED and carrier and Z1 and Z1b and Z2:
    own_m = float(np.mean([pm(p, "own_A") + pm(p, "own_B") for p in gated])) / 2
    cross_m = float(np.mean([pm(p, "crossed_A") + pm(p, "crossed_B") for p in gated])) / 2
    untr_m = float(np.mean([(p["untrained"][0] + p["untrained"][1]) / 2 for p in gated]))
    eff = [( (pm(p, "own_A") + pm(p, "own_B") - pm(p, "crossed_A") - pm(p, "crossed_B")) / 2
             / max(p["oracle_adv"], 1e-9)) for p in gated]
    R1 = ((own_m - cross_m) >= R1_MARGIN
          and all(pm(p, "own_A") + pm(p, "own_B") > pm(p, "crossed_A") + pm(p, "crossed_B")
                  for p in gated))
    rewire_survive = float(np.mean([p["rew_ratio_match"] for p in gated])) >= REWIRED_SURVIVE
    own_beats_untr = own_m > untr_m + 0.02
    pol_ctl = all(p["policy_dist_cross"] > p["policy_dist_same"] for p in gated)
    summary = dict(carrier=carrier, Z1=Z1, Z1b=Z1b, Z2=Z2, R1=R1,
                   n_gated=len(gated), own_mean=round(own_m, 4),
                   cross_mean=round(cross_m, 4), untr_mean=round(untr_m, 4),
                   eff_mean=round(float(np.mean(eff)), 4),
                   rewire_survive_match=rewire_survive,
                   own_beats_untr=own_beats_untr, pol_control_pass=pol_ctl,
                   inf_mean=round(inf_mean, 4), gen_mean=round(gen_mean, 4),
                   tv_mean=round(tv_mean, 4),
                   verdict=None)
    if not R1 or not own_beats_untr:
        summary["verdict"] = "D10B_NULL_RELATIONAL"
    elif rewire_survive:
        summary["verdict"] = "D10B_REL_POSITIVE_DEGREE_MEDIATED"
    else:
        summary["verdict"] = "D10B_RELATIONAL_POSITIVE"
elif len(gated) < MIN_GATED:
    summary = dict(carrier=carrier, Z1=Z1, Z1b=Z1b, Z2=Z2, R1=False,
                   n_gated=len(gated), verdict="D10B_INSUFFICIENT_GATED_PAIRS")
elif not carrier:
    summary = dict(carrier=False, Z1=Z1, Z1b=Z1b, Z2=Z2, R1=False,
                   n_gated=len(gated), verdict="D10B_CARRIER_FAIL")
else:
    summary = dict(carrier=carrier, Z1=Z1, Z1b=Z1b, Z2=Z2, R1=False,
                   n_gated=len(gated), verdict="D10B_TASK_NOT_OBLIGATE")

log("SUMMARY " + json.dumps(summary))
log("D10B_EXIT 0")

with open(os.path.join(OUT, "d10b_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "d10b_relational.json"), "w") as f:
    json.dump({"summary": summary, "pairs": results}, f, indent=1)
np.savez_compressed(os.path.join(OUT, "d10b_artifacts.npz"), **archive)
