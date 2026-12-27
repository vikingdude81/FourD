# UniversalEngine (FourD universality_test.py) ported to NVIDIA Warp.
# No cross-agent coupling in the step loop -> one thread per AGENT runs the
# whole time-series inside a single kernel launch. History stored per agent.
# Verify mode: en=0 deterministic pass vs numpy reference (semantics check).
import sys, time, argparse
import numpy as np
import warp as wp

# ---- shipped constants (vendored from universality_test/gpu_ensemble_sim) ----
PREF = np.array([
    [+1.0,  0.0,  0.0,  0.0],
    [ 0.0, +1.0,  0.0,  0.0],
    [ 0.0,  0.0, +1.0,  0.0],
    [ 0.0,  0.0,  0.0, +1.0],
    [-1.0, +1.0,  0.0,  0.0],
    [ 0.0, -1.0, +1.0,  0.0],
    [ 0.0,  0.0, -1.0, +1.0],
    [+1.0,  0.0,  0.0, -1.0],
], dtype=np.float32)
PREF = PREF / (np.linalg.norm(PREF, axis=1, keepdims=True) + 1e-12)
NS = 8

PARS = dict(steering=0.707, frate=0.217, en=0.25, beta=11.375,
            recov=0.025, floor=0.05, nw=0.6)

def generate_fibonacci_s3(n):
    # verbatim from gpu_ensemble_sim.py
    phi = (1 + np.sqrt(5)) / 2
    points = np.zeros((n, 4))
    for i in range(n):
        t1 = np.arccos(1 - 2 * (i + 0.5) / n)
        t2 = 2 * np.pi * ((i * phi) % 1.0)
        t3 = 2 * np.pi * ((i * phi * phi) % 1.0)
        points[i, 0] = np.sin(t1) * np.sin(t2) * np.cos(t3)
        points[i, 1] = np.sin(t1) * np.sin(t2) * np.sin(t3)
        points[i, 2] = np.sin(t1) * np.cos(t2)
        points[i, 3] = np.cos(t1)
    norms = np.linalg.norm(points, axis=1, keepdims=True) + 1e-8
    return points / norms

def build_MC_prod():
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=24, random_state=0, n_init=20).fit(generate_fibonacci_s3(600))
    c = km.cluster_centers_.copy()
    return (c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)).astype(np.float32)

# ---------------- hash RNG (Box-Muller), as validated in warp_engines --------
@wp.func
def hash_u(x: wp.int64) -> wp.float32:
    h = (x * wp.int64(6364136223846793005) + wp.int64(1442695040888963407))
    h = h ^ (h >> wp.int64(32))
    h = h * wp.int64(2246822519637272577)
    h = h ^ (h >> wp.int64(29))
    return wp.float32((h >> wp.int64(8)) & wp.int64(16777215)) / wp.float32(16777216.0)

@wp.func
def nrm_pair(x: wp.int64) -> wp.vec2f:
    h1 = wp.max(hash_u(x), wp.float32(1e-6))
    h1 = wp.min(h1, wp.float32(0.999999))
    h3 = wp.max(hash_u(x + wp.int64(7919)), wp.float32(1e-6))
    h3 = wp.min(h3, wp.float32(0.999999))
    rr = wp.sqrt(wp.float32(2.0) * wp.log(wp.float32(1.0) / (wp.float32(1.0) - h1)))
    th = wp.float32(6.283185307179586) * h3
    return wp.vec2f(rr * wp.cos(th), rr * wp.sin(th))

# ------------------------------- the kernel ----------------------------------
def make_kernel(NS, STEPS, fat_mode=0):
    """fat_mode: 0=gradual, 1=none, 2=wta, 3=stochastic."""
    @wp.kernel
    def ue_agent(U0: wp.array(dtype=wp.vec4f),
                 PREFs: wp.array(dtype=wp.vec4f),
                 MCs: wp.array(dtype=wp.vec4f),
                 F: wp.array(dtype=wp.float32),
                 SCR: wp.array(dtype=wp.float32),
                 AC: wp.array(dtype=wp.float32),
                 CL: wp.array(dtype=wp.float32),
                 BAS: wp.array(dtype=wp.int16),
                 DSU: wp.array(dtype=wp.int16),
                 steps: wp.int32, seed: wp.int64,
                 steer: wp.float32, frate: wp.float32, en: wp.float32,
                 recov: wp.float32, floorv: wp.float32, nwf: wp.float32):
        b = wp.tid()
        u = U0[b]
        fb = wp.int64(b) * wp.int64(NS)
        inv_ns = wp.float32(1.0) / wp.float32(NS)
        base = seed + wp.int64(b) * wp.int64(1000003) + wp.int64(7777799)
        for t in range(steps):
            tb = base + wp.int64(t) * wp.int64(257)
            # INFLUENCES -> effective -> activities
            asum = wp.float32(0.0)
            for s in range(NS):
                ps = PREFs[s]
                dot_us = u[0] * ps[0] + u[1] * ps[1] + u[2] * ps[2] + u[3] * ps[3]
                inf = wp.float32(0.5) + wp.float32(0.3) * dot_us
                p2 = nrm_pair(tb + wp.int64(s) * wp.int64(31))
                e = inf * wp.exp(-F[fb + wp.int64(s)]) + en * p2[0]
                e = wp.max(e, floorv)
                SCR[fb + wp.int64(s)] = e
                asum = asum + e
            for s in range(NS):
                AC[fb + wp.int64(s)] = SCR[fb + wp.int64(s)] / (asum + wp.float32(1e-8))
            # FATIGUE
            if fat_mode == 0:
                for s in range(NS):
                    a = AC[fb + wp.int64(s)]
                    ex = wp.max(a - inv_ns, wp.float32(0.02)) - wp.float32(0.02)
                    f = F[fb + wp.int64(s)] + frate * a + wp.float32(0.03) * ex
                    f = f - (wp.float32(1.0) - a) * recov
                    F[fb + wp.int64(s)] = wp.max(wp.min(f, wp.float32(3.0)), wp.float32(0.0))
            elif fat_mode == 2:
                w = wp.int32(0); bw = AC[fb]
                for s in range(NS):
                    a = AC[fb + wp.int64(s)]
                    if a > bw:
                        bw = a; w = s
                for s in range(NS):
                    f = F[fb + wp.int64(s)]
                    if s == w:
                        f = f + frate
                    F[fb + wp.int64(s)] = wp.max(wp.min(f - recov, wp.float32(3.0)), wp.float32(0.0))
            elif fat_mode == 3:
                for s in range(NS):
                    p2 = nrm_pair(tb + wp.int64(400) + wp.int64(s) * wp.int64(31))
                    f = F[fb + wp.int64(s)]
                    if p2[0] < wp.float32(0.3) * AC[fb + wp.int64(s)]:
                        f = f + frate
                    F[fb + wp.int64(s)] = wp.max(wp.min(f - recov, wp.float32(3.0)), wp.float32(0.0))
            # FORCES + DRIVE (single unrolled reduction; rest uses UPDATED fatigue)
            af = wp.vec4f(); nov = wp.vec4f(); fm = wp.vec4f()
            mrest = wp.float32(0.0)
            for s in range(NS):
                ps = PREFs[s]
                rad = u[0] * ps[0] + u[1] * ps[1] + u[2] * ps[2] + u[3] * ps[3]
                fx = ps[0] - rad * u[0]; fy = ps[1] - rad * u[1]
                fz = ps[2] - rad * u[2]; fw = ps[3] - rad * u[3]
                a = AC[fb + wp.int64(s)]
                af = af + a * wp.vec4f(fx, fy, fz, fw)
                rest = wp.exp(-F[fb + wp.int64(s)])
                nov = nov + rest * wp.vec4f(fx, fy, fz, fw)
                fm = fm + wp.vec4f(fx, fy, fz, fw)
                mrest = mrest + rest
            inv_n = wp.float32(1.0) / wp.float32(NS)
            nov = nov - (mrest * inv_n) * (fm * inv_n)
            drive = (wp.float32(1.0) - nwf) * af + nwf * nov
            # position noise, tangent-projected
            pa = nrm_pair(tb + wp.int64(900)); pb = nrm_pair(tb + wp.int64(901))
            rn = wp.vec4f(en * pa[0], en * pa[1], en * pb[0], en * pb[1])
            nrad = rn[0] * u[0] + rn[1] * u[1] + rn[2] * u[2] + rn[3] * u[3]
            drive = drive + rn - nrad * u
            nu = u + steer * drive
            nn = wp.sqrt(nu[0] * nu[0] + nu[1] * nu[1] + nu[2] * nu[2] + nu[3] * nu[3])
            u = nu / nn
            # MACRO BASIN (post-update u); CLARITY = |activity force resultant|
            bs = wp.float32(-1e9); bi = wp.int32(0)
            for m in range(24):
                cm = MCs[m]
                sim = u[0] * cm[0] + u[1] * cm[1] + u[2] * cm[2] + u[3] * cm[3]
                if sim > bs:
                    bs = sim; bi = m
            cl = wp.sqrt(af[0] * af[0] + af[1] * af[1] + af[2] * af[2] + af[3] * af[3])
            ds = wp.int32(0); da = AC[fb]
            for s in range(NS):
                a = AC[fb + wp.int64(s)]
                if a > da:
                    da = a; ds = s
            idx = wp.int64(b) * wp.int64(steps) + wp.int64(t)
            CL[idx] = cl
            BAS[idx] = wp.int16(bi)
            DSU[idx] = wp.int16(ds)
    return ue_agent

# ------------------------- numpy reference (semantics) -----------------------
def ue_ref(steps, en=0.0, n_agents=8, seed=1, fat_mode=0, P=None, MC=None, ic=None):
    P = PREF if P is None else P.astype(np.float32)
    rng = np.random.RandomState(seed)
    if ic is None:
        u = rng.randn(n_agents, 4).astype(np.float32)
        u = u / np.linalg.norm(u, axis=1, keepdims=True)
    else:
        u = np.asarray(ic, dtype=np.float32)
    fat = np.zeros((n_agents, P.shape[0]), np.float32)
    CL = np.zeros((n_agents, steps), np.float32)
    BAS = np.zeros((n_agents, steps), np.int16)
    DSU = np.zeros((n_agents, steps), np.int16)
    p = PARS
    for t in range(steps):
        inf = 0.5 + 0.3 * (u @ P.T)
        eff = inf * np.exp(-fat) + (en * rng.randn(n_agents, P.shape[0]).astype(np.float32) if en else 0.0)
        eff = np.maximum(eff, p["floor"])
        act = eff / (eff.sum(1, keepdims=True) + 1e-8)
        if fat_mode == 0:
            fat = fat + p["frate"] * act
            ex = np.maximum(act - 1.0 / P.shape[0], 0.02) - 0.02
            fat = fat + 0.03 * ex
            fat = np.clip(fat - (1.0 - act) * p["recov"], 0, 3)
        rad = (P @ u.T).T
        fcs = P[None, :, :] - rad[:, :, None] * u[:, None, :]
        af = np.einsum("ns,nsd->nd", act, fcs)
        rest = np.exp(-fat)
        nov = np.einsum("ns,nsd->nd", rest, fcs) - rest.mean(1, keepdims=True) * fcs.mean(1)
        drive = (1 - p["nw"]) * af + p["nw"] * nov
        if en:
            raw = (p["en"] * rng.randn(n_agents, 4).astype(np.float32)) if en == p["en"] else (en * rng.randn(n_agents, 4).astype(np.float32))
            nrad = (raw * u).sum(1, keepdims=True)
            drive = drive + raw - nrad * u
        nu = u + p["steering"] * drive
        u = nu / np.linalg.norm(nu, axis=1, keepdims=True)
        BAS[:, t] = (u @ MC.T).argmax(1).astype(np.int16)
        CL[:, t] = np.linalg.norm(af, axis=1)
        DSU[:, t] = act.argmax(1).astype(np.int16)
    return CL, BAS, DSU

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="verify", choices=["verify", "bench"])
    ap.add_argument("--inst", type=int, default=576)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--fat", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=9201)
    a = ap.parse_args()
    wp.init()
    MC = build_MC_prod()
    N = 128
    B = a.inst
    BT = B * N
    rng = np.random.RandomState(a.seed)
    ic = rng.randn(BT, 4).astype(np.float32)
    ic = ic / np.linalg.norm(ic, axis=1, keepdims=True)
    en = 0.0 if a.mode == "verify" else PARS["en"]
    U0 = wp.array(ic, dtype=wp.vec4f, device=a.device)
    PR = wp.array(PREF, dtype=wp.vec4f, device=a.device)
    MCg = wp.array(MC, dtype=wp.vec4f, device=a.device)
    F = wp.zeros(BT * NS, dtype=wp.float32, device=a.device)
    SCR = wp.zeros(BT * NS, dtype=wp.float32, device=a.device)
    AC = wp.zeros(BT * NS, dtype=wp.float32, device=a.device)
    CL = wp.zeros(BT * a.steps, dtype=wp.float32, device=a.device)
    BAS = wp.zeros(BT * a.steps, dtype=wp.int16, device=a.device)
    DSU = wp.zeros(BT * a.steps, dtype=wp.int16, device=a.device)
    kern = make_kernel(NS, a.steps, a.fat)
    args = dict(U0=U0, PREFs=PR, MCs=MCg, F=F, SCR=SCR, AC=AC,
                CL=CL, BAS=BAS, DSU=DSU,
                steps=a.steps, seed=wp.int64(a.seed),
                steer=PARS["steering"], frate=PARS["frate"], en=en,
                recov=PARS["recov"], floorv=PARS["floor"], nwf=PARS["nw"])
    wp.launch(kern, dim=BT, inputs=list(args.values()), device=a.device)
    wp.synchronize()
    if a.mode == "verify":
        ref_en = 0.0
        rcl, rbas, rdsu = ue_ref(a.steps, en=ref_en, n_agents=8, seed=a.seed,
                                 fat_mode=a.fat, MC=MC)
        cl = CL.numpy().reshape(B, N, a.steps)
        bas = BAS.numpy().reshape(B, N, a.steps)
        dsub = DSU.numpy().reshape(B, N, a.steps)
        dcl = np.abs(cl[0, :8] - rcl)
        dbas = (bas[0, :8] != rbas).mean()
        dds = (dsub[0, :8] != rdsu).mean()
        print(f"VERIFY en=0: max|dCL|={dcl.max():.3e}  basin mismatch={dbas:.4f}  dsub mismatch={dds:.4f}")
    else:
        t0 = time.time()
        wp.launch(kern, dim=BT, inputs=list(args.values()), device=a.device)
        wp.synchronize()
        dt = time.time() - t0
        cl = CL.numpy().reshape(B, N, a.steps)[:, :, 1000:].mean()
        bas = BAS.numpy().reshape(B, N, a.steps)
        churn = (bas[:, :, 1000:] != bas[:, :, 999:-1]).mean()
        print(f"BENCH UE inst={B} N={N} steps={a.steps} fat={a.fat}: {dt:.2f}s "
              f"({dt/B*1000:.2f} ms/inst)  clarity mean={cl.mean():.4f}  basin churn={churn:.4f}")

if __name__ == "__main__":
    main()
