"""D10 — graph-native relational developmental identity.

Two bodies share identical initial geometry W0 but develop different
connectivity W_t (clean vs lesioned history). A bearer learns a control
policy over a graph-native state x (signal injection; reward = energy
at a fixed target node) with OUTCOME access only — never edge weights.
Decisive measurement (evaluation frozen): own-pair vs crossed-pair
bearer x substrate competency.

Design constraints from D10_DESIGN_NOTE.md:
C1 scale-aware interface: dynamics uses RAW L(W) with a FIXED eta
derived from W0 for the whole pair — no per-body renormalization, so
accumulated weight magnitude is not quotiented out.
C2 graph-native loop: x_{t+1} = DECAY*(x_t - eta*L(W_t)x_t) + e_a.
C3 artifacts: W0, W_final per body, policy weights and summary saved
(npz + json); W matrices archived.

Env knobs for smoke only: D10_DEV, D10_EPISODES, D10_EVAL_EP,
D10_FIRST (steps until scoring). Smoke runs are never scored.
"""
import os, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tegmark_bridge", "outputs")
os.makedirs(OUT, exist_ok=True)

N = 24
DEV = int(os.environ.get("D10_DEV", 2000))
EP = 100            # episode length
EPISODES = int(os.environ.get("D10_EPISODES", 300))
EVAL_EP = int(os.environ.get("D10_EVAL_EP", 10))
DECAY = 0.80
BETA_H = 0.0002     # Hebbian write rate (equilibrium W* = (BETA_H/DECAY_W) x x^T)
DECAY_W = 0.0005    # slow weight leak so the lesion persists post-development
W_CLIP = 4.0
W0_P = 0.15         # initial edge density
# critical-period lesion: every target-adjacent SUPPORT edge is rescaled
# by a random factor in [LES_LO, LES_HI] (goal-region history event)
LES_LO, LES_HI = 0.3, 3.0
LES_SUPPORT = 0.01

# ---------------- thresholds (pre-registered) ----------------
Z1_INFORMED_MIN = 0.12     # informed solver competency floor
Z1B_GENERIC_MAX = 0.55     # generic policy <= this fraction of informed
Z2_TV_MIN = 0.15           # informed action-distribution TV across pair
CARRIER_DW_MIN = 0.05
CARRIER_RATIO_MIN = 2.0    # dW_pair / dW_ctrl
R1_MARGIN = 0.08           # own-pair mean - crossed mean (competency units)
REWIRED_SURVIVE = 0.80     # if C(rewired) >= .8*own -> degree-mediated
INDEP_TOL = 0.10           # independent learner own-pair replication tol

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
            # goal-region event: rescale support edges of the target and
            # of its 1-hop support ring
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

def informed(W, r, rng, ep=10, horizon=3):
    """Full-W greedy: inject (not at target) maximizing 3-step target energy."""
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
            sc[r] = -1e9  # target injection forbidden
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
            else:  # obs-greedy: inject at current max-energy node
                a = int(np.argmax(np.where(np.arange(N) == r, -1e9, x)))
            if a == r:
                a = RR[0]
            x = step_x(x, L)
            x[a] += 1.0
            x = np.clip(x, -5.0, 5.0)
            rs.append(max(x[r], 0.0))
        Cs.append(float(np.mean(rs)))
    return float(np.mean(Cs))

def train_policy(W, seed, episodes=EPISODES, lr=0.2):
    """Pre-registered learner: softmax bandit over STATIONARY single
    injection actions (the task's optimum is stationary; per-step
    credit assignment is unidentifiable under field mixing, so the
    learner explores at the stationary-policy level)."""
    rng = np.random.RandomState(seed)
    theta = np.zeros((N, N))
    b = np.zeros(N)
    L = lap(W)
    r_t = TARGET[0]
    Gs = []
    for ep in range(episodes):
        z = b.copy()
        z[r_t] = -1e9
        z -= z.max()
        p = np.exp(z); p[r_t] = 0.0; p /= p.sum()
        a = int(rng.choice(N, p=p))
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
        b += lr * (G - bl) * (e - p)
    return theta, b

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
    """Support-preserving weighted 2-swap: moves edge weights onto
    currently-diffuse pairs, preserving weighted degrees exactly."""
    W = W.copy()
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
        w1, w2 = W[a1, b1], W[a2, b2]
        W[a1, b2] += w1; W[b2, a1] += w1
        W[a2, b1] += w2; W[b1, a2] += w2
        W[a1, b1] = W[b1, a1] = 0.0
        W[a2, b2] = W[b2, a2] = 0.0
        nz = np.argwhere(np.triu(W > 0.01, 1))
    return W

results = {}
archive = {}
SEEDS = [9801, 9802, 9803, 9804, 9805]
log(f"D10 N={N} DEV={DEV} EPISODES={EPISODES} EVAL_EP={EVAL_EP}")

for si, seed in enumerate(SEEDS):
    rng_pair = np.random.RandomState(seed)
    W0 = make_W0(rng_pair)
    global ETA
    ETA = 1.0 / max(float(W0.sum(1).max()), 1e-9)
    global TARGET
    TARGET = [(seed * 7 + 3) % N]
    # shared drive sequence via identical extra seed:
    WA, livA = develop(W0, np.random.RandomState(seed + 11), False, ETA, TARGET[0])
    WB, livB = develop(W0, np.random.RandomState(seed + 11), True, ETA, TARGET[0])
    WC, livC = develop(W0, np.random.RandomState(seed + 21), False, ETA, TARGET[0])
    dW = float(np.abs(WA - WB).sum() / max(np.abs(W0).sum(), 1e-9))
    dW_ctrl = float(np.abs(WA - WC).sum() / max(np.abs(W0).sum(), 1e-9))
    global SRC
    # pre-task structural cull: goal node must have >=2 support edges
    if int((W0[TARGET[0]] > 0.01).sum()) < 2:
        log(f"pair {seed} culled: goal support degree < 2")
        continue
    degs = W0.sum(1).copy()
    degs[TARGET[0]] = -1.0
    SRC = int(np.argmax(degs))
    global RR
    RR = [int(k) for k in np.argsort(degs)[::-1][:8]]
    infA, hA = informed(WA, TARGET[0], np.random.RandomState(seed + 31))
    infB, hB = informed(WB, TARGET[0], np.random.RandomState(seed + 31))
    tv = float(0.5 * np.abs(hA - hB).sum())
    gens = [(generic(WA, TARGET[0], k) + generic(WB, TARGET[0], k)) / 2.0
            for k in ("fixed", "round", "greedy")]
    # train bearers (after gates computed; training runs regardless — gates decide verdict)
    piA = train_policy(WA, seed + 41)
    piB = train_policy(WB, seed + 42)
    piA2 = train_policy(WA, seed + 43)      # independent same-substrate learner
    piU = (np.zeros((N, N)), np.zeros(N))  # untrained (zero bias)
    rngE = np.random.RandomState(seed + 51)
    cAA = evaluate(piA, WA, rngE); cAB = evaluate(piA, WB, rngE)
    cBB = evaluate(piB, WB, rngE); cBA = evaluate(piB, WA, rngE)
    cUA = evaluate(piU, WA, rngE); cUB = evaluate(piU, WB, rngE)
    WA_rw = rewire(WA, np.random.RandomState(seed + 61))
    cA_rw = evaluate(piA, WA_rw, rngE)
    cA2A = evaluate(piA2, WA, rngE); cA2B = evaluate(piA2, WB, rngE)
    pa = np.concatenate([piA[0].ravel(), piA[1]])
    pb = np.concatenate([piB[0].ravel(), piB[1]])
    pol_diff = float(np.abs(pa - pb).sum() / max(np.abs(pa).sum() + np.abs(pb).sum(), 1e-9))
    entry = dict(seed=seed, liv=(round(livA, 4), round(livB, 4), round(livC, 4)),
                 dW=round(dW, 4), dW_ctrl=round(dW_ctrl, 4),
                 informed=(round(infA, 4), round(infB, 4)), tv=round(tv, 4),
                 generic=[round(g, 4) for g in gens],
                 own=(round(cAA, 4), round(cBB, 4)), crossed=(round(cAB, 4), round(cBA, 4)),
                 untrained=(round(cUA, 4), round(cUB, 4)),
                 own_rewired=round(cA_rw, 4), indep_own=round(cA2A, 4),
                 indep_crossed=round(cA2B, 4), policy_rel_dist=round(pol_diff, 4))
    results[seed] = entry
    log(f"body {seed}: " + json.dumps(entry))
    archive[f"W0_{seed}"] = W0
    archive[f"WA_{seed}"] = WA
    archive[f"WB_{seed}"] = WB
    archive[f"piA_{seed}_theta"] = piA[0]
    archive[f"piA_{seed}_b"] = piA[1]
    archive[f"piB_{seed}_theta"] = piB[0]
    archive[f"piB_{seed}_b"] = piB[1]
    archive[f"piA2_{seed}_theta"] = piA2[0]
    archive[f"piA2_{seed}_b"] = piA2[1]

pairs = list(results.values())
def mean(key, idx=None):
    vals = []
    for p in pairs:
        v = p[key]
        if isinstance(v, (list, tuple)):
            vals.extend(v if idx is None else [v[idx]])
        else:
            vals.append(v)
    return float(np.mean(vals))

inf_mean = mean("informed")
gen_mean = mean("generic")
# Pair eligibility for R1 (pre-registered): the pair must present a
# solvable, body-dependent task — else own-vs-cross is undefined there.
elig = [p for p in pairs if min(p["informed"]) >= 0.10 and p["tv"] >= 0.15]
log(f"eligible pairs: {len(elig)}/{len(pairs)}")
if len(elig) >= 2:
    def emean(key, plist):
        vals = []
        for p in plist:
            v = p[key]
            vals.extend(v if isinstance(v, (list, tuple)) else [v])
        return float(np.mean(vals))
    own_mean = emean("own", elig)
    cross_mean = emean("crossed", elig)
    untr_mean = emean("untrained", elig)
    rew_ratio = emean("own_rewired", elig) / max(own_mean, 1e-9)
    R1 = ((own_mean - cross_mean) >= R1_MARGIN
          and all(p["own"][0] + p["own"][1] > p["crossed"][0] + p["crossed"][1] for p in elig))
    rewire_survive = rew_ratio >= REWIRED_SURVIVE
    indep_ok = all(abs(p["indep_own"] - p["own"][0]) <= INDEP_TOL for p in elig)
    own_beats_untr = own_mean > untr_mean + 0.02
else:
    own_mean = mean("own"); cross_mean = mean("crossed")
    R1 = False; rewire_survive = False; indep_ok = False; own_beats_untr = False

carrier = all(p["dW"] >= CARRIER_DW_MIN and p["dW"] >= CARRIER_RATIO_MIN * max(p["dW_ctrl"], 1e-9) and min(p["liv"]) > 0.05 for p in pairs)
Z1 = inf_mean >= Z1_INFORMED_MIN
Z1b = gen_mean <= Z1B_GENERIC_MAX * inf_mean
Z2 = mean("tv") >= Z2_TV_MIN

if not carrier:
    verdict = "D10_CARRIER_FAIL"
elif not (Z1 and Z1b and Z2):
    verdict = "D10_TASK_NOT_OBLIGATE"
elif not R1 or not own_beats_untr:
    verdict = "D10_NULL_RELATIONAL"
elif rewire_survive:
    verdict = "D10_REL_POSITIVE_DEGREE_MEDIATED"
elif not indep_ok:
    verdict = "D10_REL_POSITIVE_NO_REPLICATION"
else:
    verdict = "D10_RELATIONAL_POSITIVE"

summary = dict(carrier=carrier, Z1=Z1, Z1b=Z1b, Z2=Z2, R1=R1,
               rewire_survive=rewire_survive, indep_ok=indep_ok,
               own_beats_untr=own_beats_untr,
               inf_mean=round(inf_mean, 4), gen_mean=round(gen_mean, 4),
               own_mean=round(own_mean, 4), cross_mean=round(cross_mean, 4),
               tv_mean=round(mean("tv"), 4), policy_rel_dist_mean=round(mean("policy_rel_dist"), 4),
               verdict=verdict)
log("SUMMARY " + json.dumps(summary))
log("D10_EXIT 0")

with open(os.path.join(OUT, "d10_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
with open(os.path.join(OUT, "d10_relational.json"), "w") as f:
    json.dump({"summary": summary, "pairs": results}, f, indent=1)
np.savez_compressed(os.path.join(OUT, "d10_artifacts.npz"), **archive)
