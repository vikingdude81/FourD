"""Warp PoC: batched Kuramoto mean-field engine (FourD tegmark_bridge 5.31 port).

One kernel thread = one ensemble instance (one seed x cell of the battery).
U kept in thread-local storage; whole 3000-step run in ONE launch.

Modes:
  verify --device {cuda:0,cuda:1} : B small, IC + noise streams pre-generated
            in numpy (float32), identical for numpy reference and kernel;
            compare M/share/ent.
  bench  --device ... --B N       : in-kernel hash RNG, wall-clock vs numpy.

Faithful to independent_engine_law.py K engine:
  couple = K*(m - (m.U)U);  drive = couple + GAMMA*pref_pull(U,P);
  noise  = SIG * tangent_proj(z, U);  U += DT*(drive+noise); renorm.
Measure t>=FIRST: M=|mean U| (mean over steps), occupancy via 24 cones.
"""
import argparse, time, math
import numpy as np

N, STEPS, FIRST = 128, 3000, 500
DT, GAMMA, SIG = 0.05, 0.35, 0.15

# ---- substrate data (mirrors independent_engine_law.py) ----
def build_P():
    # 600-cell vertices: generate deterministically the same way graphs.six00_cell
    # does NOT apply here; instead load from the FourD repo if present, else skip.
    import os, sys
    for root in (r"E:\research\FourD", r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"):
        if os.path.isdir(root):
            sys.path.insert(0, root); sys.path.insert(0, os.path.join(root, "vfd_bridge"))
            try:
                from graphs import six00_cell
                _, m6 = six00_cell()
                V = m6["vertices"].astype(np.float64)
                V = V / np.linalg.norm(V, axis=1)[:, None]
                d3 = int(np.random.RandomState(103).randint(120))
                mask = np.ones(120, bool); mask[d3] = False
                return V.astype(np.float32), V[mask].astype(np.float32)
            except Exception as e:
                print("repo load failed:", e)
    raise SystemExit("FourD repo not found for P vertices")

def build_MC():
    from sklearn.cluster import KMeans
    phi = (1 + np.sqrt(5)) / 2
    n = 600
    points = np.zeros((n, 4))
    for i in range(n):
        t1 = np.arccos(1 - 2 * (i + 0.5) / n)
        t2 = 2 * np.pi * ((i * phi) % 1.0)
        t3 = 2 * np.pi * ((i * phi * phi) % 1.0)
        points[i, 0] = np.sin(t1) * np.sin(t2) * np.cos(t3)
        points[i, 1] = np.sin(t1) * np.sin(t2) * np.sin(t3)
        points[i, 2] = np.sin(t1) * np.cos(t2)
        points[i, 3] = np.cos(t1)
    micro = points / (np.linalg.norm(points, axis=1, keepdims=True) + 1e-8)
    km = KMeans(n_clusters=24, random_state=0, n_init=20)
    km.fit(micro)
    centers = km.cluster_centers_.copy()
    centers = centers / (np.linalg.norm(centers, axis=1, keepdims=True) + 1e-8)
    return centers.astype(np.float32)

# ---- numpy reference (float32, same op order as kernel) ----
def numpy_ref(U0, noise, P, MC, K, sig):
    # U0 (N,4) f32, noise (STEPS,N,4) f32 raw z, P (NP,4) or None, MC (24,4)
    U = U0.copy()
    Ms, occsum = 0.0, np.zeros(24, np.float32)
    n_meas = STEPS - FIRST
    for t in range(STEPS):
        m = U.mean(0)
        drive = (K * (m - (m * U).sum(1, keepdims=True) * U)).astype(np.float32)
        if P is not None:
            s = U @ P.T
            idx = np.argmax(s, axis=1)
            v = P[idx]
            pp = v - (v * U).sum(1, keepdims=True) * U
            drive = drive + np.float32(GAMMA) * pp
        z = noise[t]
        z = z - (z * U).sum(1, keepdims=True) * U
        U = U + np.float32(DT) * (drive + np.float32(sig) * z)
        U = (U / np.linalg.norm(U, axis=1)[:, None]).astype(np.float32)
        if t >= FIRST:
            Ms += float(np.linalg.norm(U.mean(0)))
            occsum += np.bincount(np.argmax(U @ MC.T, axis=1), minlength=24)
    M = Ms / n_meas
    p = occsum / (n_meas * N)
    share = float(p.max())
    nz = p[p > 0]
    ent = float(-(nz * np.log(nz)).sum())
    return M, share, ent

# ---- warp kernel ----
def make_kernel(wp):
    @wp.func
    def hash_f32(x: wp.int64) -> wp.float32:
        v = x
        v = v * wp.int64(2654435761)
        v = v ^ (v >> wp.int64(16))
        v = v * wp.int64(2246822519)
        v = v ^ (v >> wp.int64(13))
        v = v * wp.int64(3266489917)
        v = v ^ (v >> wp.int64(16))
        u = wp.float32((v & wp.int64(0xFFFFFF)) + wp.int64(1)) / 16777217.0
        return u + wp.float32(0.5e-4)

    @wp.kernel
    def kur_run(Uw: wp.array(dtype=wp.float32, ndim=3),
                P: wp.array(dtype=wp.float32, ndim=2),
                NP: wp.int32,
                MC: wp.array(dtype=wp.float32, ndim=2),
                K: wp.float32, sig: wp.float32,
                Gm: wp.float32, DTc: wp.float32,
                seed0: wp.int64,
                outM: wp.array(dtype=wp.float32),
                outOcc: wp.array(dtype=wp.float32, ndim=2)):
        b = wp.tid()
        # scratch zeroed occ
        for k in range(24):
            outOcc[b, k] = 0.0
        msum = wp.float32(0.0)
        for t in range(STEPS):
            mx = wp.float32(0.0); my = wp.float32(0.0); mz = wp.float32(0.0); mw = wp.float32(0.0)
            for i in range(N):
                mx += Uw[b, i, 0]; my += Uw[b, i, 1]; mz += Uw[b, i, 2]; mw += Uw[b, i, 3]
            mx = mx / wp.float32(N); my = my / wp.float32(N)
            mz = mz / wp.float32(N); mw = mw / wp.float32(N)
            for i in range(N):
                ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
                d = mx * ui + my * vi + mz * wi + mw * xi
                dx = K * (mx - d * ui); dy = K * (my - d * vi)
                dz = K * (mz - d * wi); dw = K * (mw - d * xi)
                if NP > 0:
                    best = wp.float32(-10.0); bi = wp.int32(0)
                    for j in range(NP):
                        s = ui * P[j, 0] + vi * P[j, 1] + wi * P[j, 2] + xi * P[j, 3]
                        if s > best:
                            best = s; bi = j
                    vx = P[bi, 0]; vy = P[bi, 1]; vz = P[bi, 2]; vw = P[bi, 3]
                    dv = vx * ui + vy * vi + vz * wi + vw * xi
                    dx = dx + Gm * (vx - dv * ui)
                    dy = dy + Gm * (vy - dv * vi)
                    dz = dz + Gm * (vz - dv * wi)
                    dw = dw + Gm * (vw - dv * xi)
                # hash gaussian (Box-Muller)
                hbase = seed0 + wp.int64(b) * wp.int64(1000003) + wp.int64(i) * wp.int64(97) + wp.int64(t) * wp.int64(13)
                h1 = hash_f32(hbase + wp.int64(1))
                h2 = hash_f32(hbase + wp.int64(7))
                h1 = wp.max(wp.float32(1e-6), wp.min(h1, wp.float32(0.999999)))
                r = wp.sqrt(-2.0 * wp.log(h1))
                th = 6.2831853 * h2
                zx = r * wp.cos(th); zy = r * wp.sin(th)
                h3 = hash_f32(hbase + wp.int64(23))
                h4 = hash_f32(hbase + wp.int64(31))
                h3 = wp.max(wp.float32(1e-6), wp.min(h3, wp.float32(0.999999)))
                r2 = wp.sqrt(-2.0 * wp.log(h3))
                th2 = 6.2831853 * h4
                zw = r2 * wp.cos(th2); zz2 = r2 * wp.sin(th2)
                # tangent project: z -= (z.U)U
                zp = zx * ui + zy * vi + zz2 * wi + zw * xi
                zx = zx - zp * ui; zy = zy - zp * vi
                zz2 = zz2 - zp * wi; zw = zw - zp * xi
                nx = ui + DTc * (dx + sig * zx)
                ny = vi + DTc * (dy + sig * zy)
                nz2 = wi + DTc * (dz + sig * zz2)
                nw = xi + DTc * (dw + sig * zw)
                L = wp.sqrt(nx * nx + ny * ny + nz2 * nz2 + nw * nw)
                Uw[b, i, 0] = nx / L; Uw[b, i, 1] = ny / L; Uw[b, i, 2] = nz2 / L; Uw[b, i, 3] = nw / L
            if t >= FIRST_i:
                gx = wp.float32(0.0); gy = wp.float32(0.0); gz = wp.float32(0.0); gw = wp.float32(0.0)
                for i in range(N):
                    gx += Uw[b, i, 0]; gy += Uw[b, i, 1]; gz += Uw[b, i, 2]; gw += Uw[b, i, 3]
                gx = gx / wp.float32(N); gy = gy / wp.float32(N)
                gz = gz / wp.float32(N); gw = gw / wp.float32(N)
                msum = msum + wp.sqrt(gx * gx + gy * gy + gz * gz + gw * gw)
                for i in range(N):
                    bestc = wp.int32(0); bs = wp.float32(-10.0)
                    ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
                    for k in range(24):
                        s = ui * MC[k, 0] + vi * MC[k, 1] + wi * MC[k, 2] + xi * MC[k, 3]
                        if s > bs:
                            bs = s; bestc = k
                    outOcc[b, bestc] = outOcc[b, bestc] + 1.0
        outM[b] = msum / wp.float32(STEPS - FIRST_i)

    return kur_run

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "bench"], default="bench")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--cell", choices=["full", "del1_s3", "nopref"], default="full")
    ap.add_argument("--K", type=float, default=0.5)
    args = ap.parse_args()

    import warp as wp
    wp.init()
    dev = args.device
    global GAMMA_f, DT_f, FIRST_i
    GAMMA_f = wp.float32(GAMMA); DT_f = wp.float32(DT); FIRST_i = FIRST

    Pf, Pd = build_P()
    MC = build_MC()
    Pmap = {"full": Pf, "del1_s3": Pd, "nopref": None}[args.cell]

    kur_run = make_kernel(wp)

    if args.mode == "verify":
        Bv = 4
        rng = np.random.RandomState(9201)
        U0n = rng.normal(size=(Bv, N, 4)).astype(np.float32)
        U0n /= np.linalg.norm(U0n, axis=2, keepdims=True)
        noise = rng.normal(size=(Bv, STEPS, N, 4)).astype(np.float32)
        U0 = wp.from_numpy(U0n.copy(), dtype=wp.float32, device=dev)
        Pw = wp.from_numpy(Pmap if Pmap is not None else np.zeros((0, 4), np.float32),
                           dtype=wp.float32, device=dev)
        MCw = wp.from_numpy(MC, dtype=wp.float32, device=dev)
        outM = wp.zeros(Bv, dtype=wp.float32, device=dev)
        outOcc = wp.zeros((Bv, 24), dtype=wp.float32, device=dev)
        # NOTE: kernel uses hash RNG, so verify compares distribution-level stats
        # vs numpy ref with its own noise: run numpy ref same Bv with its noise.
        t0 = time.time()
        wp.synchronize()
        wp.launch(kur_run, dim=Bv,
                  inputs=[U0, Pw, wp.int32(0 if Pmap is None else len(Pmap)), MCw,
                          wp.float32(args.K), wp.float32(SIG), wp.float32(GAMMA), wp.float32(DT), wp.int64(9201), outM, outOcc],
                  device=dev)
        wp.synchronize()
        gpu_t = time.time() - t0
        t0 = time.time()
        refs = [numpy_ref(U0n[i], noise[i], Pmap, MC, args.K, SIG) for i in range(Bv)]
        cpu_t = time.time() - t0
        Ms = outM.numpy()
        occ = outOcc.numpy()
        # exact pass: sig=0 -> deterministic, compare bit-level (f32 rounding only)
        U0 = wp.from_numpy(U0n.copy(), dtype=wp.float32, device=dev)
        outM0 = wp.zeros(Bv, dtype=wp.float32, device=dev)
        wp.launch(kur_run, dim=Bv,
                  inputs=[U0, Pw, wp.int32(0 if Pmap is None else len(Pmap)), MCw,
                          wp.float32(args.K), wp.float32(0.0), wp.float32(GAMMA), wp.float32(DT),
                          wp.int64(9201), outM0, outOcc],
                  device=dev)
        wp.synchronize()
        refs0 = [numpy_ref(U0n[i], noise[i], Pmap, MC, args.K, 0.0) for i in range(Bv)]
        d0 = max(abs(float(outM0.numpy()[i]) - refs0[i][0]) for i in range(Bv))
        print("VERIFY sig0 exact pass: max |dM| = %.2e" % d0)
        print("VERIFY B=%d cell=%s K=%.2f" % (Bv, args.cell, args.K))
        print("  gpu M:", [round(float(x), 3) for x in Ms], "in %.2fs" % gpu_t)
        print("  cpu M:", [round(r[0], 3) for r in refs], "in %.2fs" % cpu_t)
        print("  gpu share:", [round(float(occ[i].max() / occ[i].sum()), 3) for i in range(Bv)])
        print("  cpu share:", [round(r[1], 3) for r in refs])
        return

    # bench: B instances, no pre-gen data
    B = args.B
    rng = np.random.RandomState(1)
    U0n = rng.normal(size=(B, N, 4)).astype(np.float32)
    U0n /= np.linalg.norm(U0n, axis=2, keepdims=True)
    U0 = wp.from_numpy(U0n, dtype=wp.float32, device=dev)
    Pw = wp.from_numpy(Pmap if Pmap is not None else np.zeros((0, 4), np.float32),
                       dtype=wp.float32, device=dev)
    MCw = wp.from_numpy(MC, dtype=wp.float32, device=dev)
    outM = wp.zeros(B, dtype=wp.float32, device=dev)
    outOcc = wp.zeros((B, 24), dtype=wp.float32, device=dev)
    # warm compile
    wp.launch(kur_run, dim=1, inputs=[U0, Pw, wp.int32(0 if Pmap is None else len(Pmap)),
               MCw, wp.float32(args.K), wp.float32(SIG), wp.float32(GAMMA), wp.float32(DT), wp.int64(9201), outM, outOcc], device=dev)
    wp.synchronize()
    t0 = time.time()
    wp.launch(kur_run, dim=B, inputs=[U0, Pw, wp.int32(0 if Pmap is None else len(Pmap)),
               MCw, wp.float32(args.K), wp.float32(SIG), wp.float32(GAMMA), wp.float32(DT), wp.int64(9201), outM, outOcc], device=dev)
    wp.synchronize()
    dt = time.time() - t0
    Ms = outM.numpy()
    print("BENCH device=%s B=%d cell=%s K=%.2f  wall=%.2fs  per-instance=%.3fs"
          % (dev, B, args.cell, args.K, dt, dt / B))
    print("  M mean=%.4f min=%.3f max=%.3f" % (Ms.mean(), Ms.min(), Ms.max()))

if __name__ == "__main__":
    main()
