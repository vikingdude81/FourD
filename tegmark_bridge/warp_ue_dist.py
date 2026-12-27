# ============================================================================
# PREREG wu-dist-2026-12-26 (frozen before run) — warp_ue noise-path
# DISTRIBUTION FIDELITY GATE.
# Closes the debt flagged in the warp-port commit: UniversalEngine at en>0
# uses hash-RNG noise on GPU vs RandomState noise on CPU. Bit-exactness is
# impossible by design; equivalence must be DISTRIBUTIONAL before any ledger
# citation of warped UE noise results.
#
# Apparatus (frozen):
#   - shipped PARS (steering .707, frate .217, en .25, recov .025, floor .05,
#     nw .6), fat_mode=0 (gradual), steps=4000, NS=8 agents/engine,
#     shipped PREF + KMeans(24) MC_prod (random_state=0, n_init=20).
#   - ARMS: WARP = 64 engines (threads) on GPU, per-engine base seed
#     SEED0 + b*1000003 + 7777799 (kernel-fixed hash stream).
#     CPU = 64 engines numpy ue_ref, noise seed SEED0 + e*104729.
#     Noise families deliberately DIFFERENT: the gate tests distributional
#     equivalence across RNG families, not stream identity.
#   - MATCHED ICs: engine e initialized from RandomState(31000+e).randn(8,4)
#     normalized, IDENTICAL rows in both arms.
#   - SEED0 = 4200 (FourD namespace; fresh, never used by D/E-series).
#
# Observables per engine, window t in [1000,4000):
#   O1 clarity_mean   = mean CL
#   O2 basin_churn    = mean(BAS[t] != BAS[t-1])
#   O3 dsu_churn      = mean(DSU[t] != DSU[t-1])
#   O4 basin_entropy  = mean over agents of Shannon entropy of BAS histogram
#                       / ln(24)
#
# Gates (ALL must hold; fail-closed):
#   G1 EQUIV: |mean_W - mean_C| <= 0.02 for each of O1..O4.
#   G2 KS: two-sample KS p >= 0.01 for each of O1..O4 (n=64 vs 64).
#   G3 SANITY: clarity_mean within [0.05, 0.9] in BOTH arms (anti-degenerate).
#
# Artifact: results/warp_ue_dist_2026-12-26.json written ONLY on PASS;
# one-shot (refuses overwrite); FAIL -> exit 1, no artifact.
#
# AMEND-1 (logged after first execution FAILED as registered):
#   Diagnosis: warp_ue.py nrm_pair used rr=sqrt(-ln(1-h)) — Box-Muller
#   missing the factor 2 -> all warp noise channels had variance 1/2
#   (effective noise 0.707x). numpy replica of the exact key stream measured
#   var=0.49, zero autocorrelation: pure scale bug. K/V ports
#   (warp_engines/chunked/kur_poc) were ALWAYS correct (sqrt(-2 log h));
#   the bug is confined to the vendored UE copy. First FAIL preserved in
#   session history + commit message; kernel fixed to sqrt(2*log(...)) and
#   gate re-executed unchanged otherwise.
# ============================================================================
import sys, os, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import warp as wp
from warp_ue import PREF, PARS, NS, build_MC_prod, make_kernel, ue_ref

SEED0 = 4200
REPS = 64
STEPS = 4000
WIN = 1000
ARTIFACT = os.path.join(HERE, "..", "results", "warp_ue_dist_2026-12-26.json")


def ics():
    out = []
    for e in range(REPS):
        a = np.random.RandomState(31000 + e).randn(NS, 4).astype(np.float32)
        out.append(a / np.linalg.norm(a, axis=1, keepdims=True))
    return out


def observables(cl, bas, dsu):
    # cl, bas, dsu: (8, STEPS)
    o1 = cl[:, WIN:].mean()
    o2 = (bas[:, WIN:] != bas[:, WIN - 1:-1]).mean()
    o3 = (dsu[:, WIN:] != dsu[:, WIN - 1:-1]).mean()
    ents = []
    for a in range(bas.shape[0]):
        hist = np.bincount(bas[a, WIN:].astype(np.int64), minlength=24).astype(np.float64)
        p = hist / hist.sum()
        p = p[p > 0]
        ents.append(-(p * np.log(p)).sum() / np.log(24))
    o4 = float(np.mean(ents))
    return [float(o1), float(o2), float(o3), float(o4)]


def _cpu_engine(args):
    e, ic, MC = args
    cl, bas, dsu = ue_ref(STEPS, en=PARS["en"], n_agents=NS, seed=SEED0 + e * 104729,
                          fat_mode=0, MC=MC, ic=ic)
    return observables(cl, bas, dsu)


def main():
    if os.path.exists(ARTIFACT):
        print("ONE-SHOT REFUSED: artifact exists, not overwriting:", ARTIFACT)
        sys.exit(1)
    wp.init()
    MC = build_MC_prod()
    IC = ics()

    # ---- WARP arm ----
    dev = "cuda:0"
    BT = REPS * NS  # one thread per agent; engine e = threads [e*NS, (e+1)*NS)
    U0 = wp.array(np.concatenate(IC, axis=0), dtype=wp.vec4f, device=dev)
    PR = wp.array(PREF, dtype=wp.vec4f, device=dev)
    MCg = wp.array(MC, dtype=wp.vec4f, device=dev)
    F = wp.zeros(BT * NS, dtype=wp.float32, device=dev)
    SCR = wp.zeros(BT * NS, dtype=wp.float32, device=dev)
    AC = wp.zeros(BT * NS, dtype=wp.float32, device=dev)
    CL = wp.zeros(BT * STEPS, dtype=wp.float32, device=dev)
    BAS = wp.zeros(BT * STEPS, dtype=wp.int16, device=dev)
    DSU = wp.zeros(BT * STEPS, dtype=wp.int16, device=dev)
    kern = make_kernel(NS, STEPS, 0)
    t0 = time.time()
    wp.launch(kern, dim=BT,
              inputs=[U0, PR, MCg, F, SCR, AC, CL, BAS, DSU,
                      STEPS, wp.int64(SEED0),
                      PARS["steering"], PARS["frate"], PARS["en"],
                      PARS["recov"], PARS["floor"], PARS["nw"]],
              device=dev)
    wp.synchronize()
    warp_wall = time.time() - t0
    cl = CL.numpy().reshape(REPS, NS, STEPS)
    bas = BAS.numpy().reshape(REPS, NS, STEPS)
    dsu = DSU.numpy().reshape(REPS, NS, STEPS)
    W = np.array([observables(cl[b], bas[b], dsu[b]) for b in range(REPS)])

    # ---- CPU arm (parallel workers, numpy ue_ref) ----
    import multiprocessing as mp
    t0 = time.time()
    with mp.Pool(16) as pool:
        C = np.array(pool.map(_cpu_engine, [(e, IC[e], MC) for e in range(REPS)]))
    cpu_wall = time.time() - t0

    names = ["clarity_mean", "basin_churn", "dsu_churn", "basin_entropy"]
    from scipy import stats as st
    gates, rows = [], []
    for i, nm in enumerate(names):
        mw, mc = W[:, i].mean(), C[:, i].mean()
        sd = np.sqrt((W[:, i].var() + C[:, i].var()) / 2)
        g1 = abs(mw - mc) <= 0.02
        ks = st.ks_2samp(W[:, i], C[:, i])
        g2 = ks.pvalue >= 0.01
        rows.append(dict(observable=nm, mean_warp=float(mw), mean_cpu=float(mc),
                         abs_diff=abs(mw - mc), pooled_sd=float(sd),
                         ks_stat=float(ks.statistic), ks_p=float(ks.pvalue),
                         G1_EQUIV=bool(g1), G2_KS=bool(g2)))
        gates.extend([g1, g2])
    for arm, arr in (("warp", W), ("cpu", C)):
        g3 = 0.05 <= arr[:, 0].mean() <= 0.9
        rows.append(dict(observable=f"sanity_clarity[{arm}]",
                         mean=float(arr[:, 0].mean()), G3_SANITY=bool(g3)))
        gates.append(g3)
    passed = all(gates)
    out = dict(prereg="wu-dist-2026-12-26", passed=bool(passed),
               seed0=SEED0, reps=REPS, steps=STEPS, fat_mode=0, pars=PARS,
               wall_warp_s=round(warp_wall, 3), wall_cpu_s=round(cpu_wall, 3),
               speedup_walltime=round(cpu_wall / warp_wall, 1),
               per_observable=rows)
    print(json.dumps(out, indent=1))
    if not passed:
        print("DISTRIBUTION GATE FAIL — no artifact written (fail-closed)")
        sys.exit(1)
    os.makedirs(os.path.dirname(ARTIFACT), exist_ok=True)
    with open(ARTIFACT, "w") as f:
        json.dump(out, f, indent=1)
    print("ARTIFACT:", ARTIFACT)


if __name__ == "__main__":
    main()
