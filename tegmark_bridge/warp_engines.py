"""Warp port of BOTH independent universality engines (FourD tegmark_bridge).

Engine K: Kuramoto mean-field. Engine V: Vicsek top-8 neighbours.
Per-instance substrates: full600 / del1_s3 / nopref (padded P, per-instance NP).
One kernel thread = one ensemble instance; whole 3000-step run in ONE launch.

Faithful to independent_engine_law.py:
  K: couple = K*(m - (m.U)U)
  V: top-8 by dot (self excluded), meanN normalized, couple = K*(meanN - U)
  drive = couple + GAMMA*pref_pull(U,P); noise = SIG*tangent(z); U += DT*drive+noise; renorm.
Measure t>=FIRST: M=|mean U|, occupancy via 24 cones (share, ent).

Modes:
  verify --kind K|V --sub full|del1|nopref --K x : sig=0 vs numpy ref
  bench  --kind K|V --seeds S                    : 4K x 3sub x S instances
"""
import argparse, time
import numpy as np

N, STEPS, FIRST = 128, 3000, 500
DT, GAMMA, SIG = 0.05, 0.35, 0.15
KSCAN = (0.0, 0.1, 0.5, 1.0)

def build_P():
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
                Ppad = np.zeros((2, 120, 4), np.float32)
                Ppad[0] = V.astype(np.float32)
                Vd = V[mask].astype(np.float32)
                Ppad[1, :119] = Vd
                Ppad[1, 119] = Ppad[1, 0]  # dup junk row, never read (NP=119)
                return Ppad, V.astype(np.float32), Vd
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

# ---- numpy reference (float32, same op order) ----
def numpy_ref(kind, U0, P, MC, K, sig, seed_unused=0):
    U = U0.copy()
    Ms, occsum = 0.0, np.zeros(24, np.float64)
    n_meas = STEPS - FIRST
    for t in range(STEPS):
        if kind == "K":
            m = U.mean(0)
            drive = (K * (m - (m * U).sum(1, keepdims=True) * U)).astype(np.float32)
        else:
            A = U @ U.T; np.fill_diagonal(A, -2)
            nb = np.argsort(-A, axis=1)[:, :8]
            meanN = U[nb].mean(1)
            meanN /= np.linalg.norm(meanN, axis=1)[:, None]
            drive = (K * (meanN - U)).astype(np.float32)
        if P is not None:
            s = U @ P.T
            v = P[np.argmax(s, axis=1)]
            drive = drive + np.float32(GAMMA) * (v - (v * U).sum(1, keepdims=True) * U)
        rng2 = None
        if sig > 0:
            z = U0 * 0 + np.random.RandomState(t * 7919 + 5).normal(size=U.shape).astype(np.float32)
            z = z - (z * U).sum(1, keepdims=True) * U
            U = U + np.float32(DT) * (drive + np.float32(sig) * z)
        else:
            U = U + np.float32(DT) * drive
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
FIRST_i = FIRST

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
    def eng_run(Uw: wp.array(dtype=wp.float32, ndim=3),
                Pp: wp.array(dtype=wp.float32, ndim=3),
                Sub: wp.array(dtype=wp.int32), NParr: wp.array(dtype=wp.int32),
                MC: wp.array(dtype=wp.float32, ndim=2),
                kind: wp.int32, K: wp.float32, sig: wp.float32,
                Gm: wp.float32, DTc: wp.float32,
                seed0: wp.int64,
                outM: wp.array(dtype=wp.float32),
                outOcc: wp.array(dtype=wp.float32, ndim=2)):
        b = wp.tid()
        for k in range(24):
            outOcc[b, k] = 0.0
        msum = wp.float32(0.0)
        si = Sub[b]
        NPb = NParr[b]
        mx = wp.float32(0.0); my = wp.float32(0.0); mz = wp.float32(0.0); mw = wp.float32(0.0)
        for t in range(STEPS):
            if kind == 0:
                mx = wp.float32(0.0); my = wp.float32(0.0); mz = wp.float32(0.0); mw = wp.float32(0.0)
                for i in range(N):
                    mx += Uw[b, i, 0]; my += Uw[b, i, 1]; mz += Uw[b, i, 2]; mw += Uw[b, i, 3]
                mx = mx / wp.float32(N); my = my / wp.float32(N)
                mz = mz / wp.float32(N); mw = mw / wp.float32(N)
            for i in range(N):
                ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
                if kind == 0:
                    d = mx * ui + my * vi + mz * wi + mw * xi
                    dx = K * (mx - d * ui); dy = K * (my - d * vi)
                    dz = K * (mz - d * wi); dw = K * (mw - d * xi)
                else:
                    # Vicsek top-8: 8 exclusion scans over neighbours
                    sx = wp.float32(0.0); sy = wp.float32(0.0); sz = wp.float32(0.0); sw = wp.float32(0.0)
                    e0 = wp.int32(-1); e1 = wp.int32(-1); e2 = wp.int32(-1); e3 = wp.int32(-1)
                    e4 = wp.int32(-1); e5 = wp.int32(-1); e6 = wp.int32(-1); e7 = wp.int32(-1)
                    for r in range(8):
                        best = wp.float32(-10.0); bi = wp.int32(0)
                        first = wp.int32(1)
                        for j in range(N):
                            skip = wp.int32(0)
                            if j == i:
                                skip = wp.int32(1)
                            if j == e0 or j == e1 or j == e2 or j == e3 or j == e4 or j == e5 or j == e6 or j == e7:
                                skip = wp.int32(1)
                            if skip == 0:
                                s = ui * Uw[b, j, 0] + vi * Uw[b, j, 1] + wi * Uw[b, j, 2] + xi * Uw[b, j, 3]
                                if first == 1 or s > best:
                                    best = s; bi = j; first = wp.int32(0)
                        sx += Uw[b, bi, 0]; sy += Uw[b, bi, 1]; sz += Uw[b, bi, 2]; sw += Uw[b, bi, 3]
                        e7 = e6; e6 = e5; e5 = e4; e4 = e3; e3 = e2; e2 = e1; e1 = e0; e0 = bi
                    ln = wp.sqrt(sx * sx + sy * sy + sz * sz + sw * sw)
                    nx8 = sx / ln; ny8 = sy / ln; nz8 = sz / ln; nw8 = sw / ln
                    dx = K * (nx8 - ui); dy = K * (ny8 - vi)
                    dz = K * (nz8 - wi); dw = K * (nw8 - xi)
                if NPb > 0:
                    best = wp.float32(-10.0); bi = wp.int32(0)
                    for j in range(NPb):
                        s = ui * Pp[si, j, 0] + vi * Pp[si, j, 1] + wi * Pp[si, j, 2] + xi * Pp[si, j, 3]
                        if s > best:
                            best = s; bi = j
                    vx = Pp[si, bi, 0]; vy = Pp[si, bi, 1]; vz = Pp[si, bi, 2]; vw = Pp[si, bi, 3]
                    dv = vx * ui + vy * vi + vz * wi + vw * xi
                    dx = dx + Gm * (vx - dv * ui)
                    dy = dy + Gm * (vy - dv * vi)
                    dz = dz + Gm * (vz - dv * wi)
                    dw = dw + Gm * (vw - dv * xi)
                hbase = seed0 + wp.int64(b) * wp.int64(1000003) + wp.int64(i) * wp.int64(97) + wp.int64(t) * wp.int64(13)
                h1 = hash_f32(hbase + wp.int64(1))
                h2 = hash_f32(hbase + wp.int64(7))
                h1 = wp.max(wp.float32(1e-6), wp.min(h1, wp.float32(0.999999)))
                rr = wp.sqrt(-2.0 * wp.log(h1))
                th = 6.2831853 * h2
                zx = rr * wp.cos(th); zy = rr * wp.sin(th)
                h3 = hash_f32(hbase + wp.int64(23))
                h4 = hash_f32(hbase + wp.int64(31))
                h3 = wp.max(wp.float32(1e-6), wp.min(h3, wp.float32(0.999999)))
                rr2 = wp.sqrt(-2.0 * wp.log(h3))
                th2 = 6.2831853 * h4
                zw = rr2 * wp.cos(th2); zz2 = rr2 * wp.sin(th2)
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

    return eng_run

def stats_from_occ(occ):
    p = occ / (occ.sum(axis=1, keepdims=True))
    share = p.max(axis=1)
    ent = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0)).sum(axis=1)
    return share, ent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["verify", "bench"], default="bench")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--kind", choices=["K", "V"], default="V")
    ap.add_argument("--sub", choices=["full", "del1", "nopref"], default="full")
    ap.add_argument("--K", type=float, default=0.5)
    ap.add_argument("--seeds", type=int, default=3, help="bench: seeds per (K,sub) cell")
    args = ap.parse_args()

    import warp as wp
    wp.init()
    dev = args.device
    Ppad, Vfull, Vdel = build_P()
    MCn = build_MC()

    kind_i = 0 if args.kind == "K" else 1
    MC = wp.from_numpy(MCn, dtype=wp.float32, device=dev)
    Ppw = wp.from_numpy(Ppad, dtype=wp.float32, device=dev)
    Gm = wp.float32(GAMMA); DTc = wp.float32(DT)

    if args.mode == "verify":
        # single instance, sig=0, pre-generated IC
        rng = np.random.RandomState(9201)
        U0 = rng.normal(size=(N, 4)).astype(np.float32)
        U0 /= np.linalg.norm(U0, axis=1, keepdims=True)
        Pcpu = {"full": Vfull, "del1": Vdel, "nopref": None}[args.sub]
        sub_i = {"full": 0, "del1": 1, "nopref": 2}[args.sub]
        npcp = {"full": 120, "del1": 119, "nopref": 0}[args.sub]
        t0 = time.time()
        Mr, shr, ent = numpy_ref(args.kind, U0, Pcpu, MCn, np.float32(args.K), 0.0)
        t_cpu = time.time() - t0
        Uw = wp.from_numpy(np.stack([U0]).copy(), dtype=wp.float32, device=dev)
        Sub = wp.from_numpy(np.array([sub_i], np.int32), dtype=wp.int32, device=dev)
        NPa = wp.from_numpy(np.array([npcp], np.int32), dtype=wp.int32, device=dev)
        outM = wp.zeros(1, dtype=wp.float32, device=dev)
        outOcc = wp.zeros((1, 24), dtype=wp.float32, device=dev)
        t0 = time.time()
        wp.launch(eng, dim=1, inputs=[Uw, Ppw, Sub, NPa, MC, kind_i, wp.float32(args.K), wp.float32(0.0),
                                      Gm, DTc, wp.int64(9201), outM, outOcc], device=dev)
        wp.synchronize()
        t_gpu = time.time() - t0
        Mg = outM.numpy()[0]
        print(f"VERIFY kind={args.kind} sub={args.sub} K={args.K} sig=0")
        print(f"  cpu M={Mr:.6f} share={shr:.4f} ent={ent:.4f} ({t_cpu:.2f}s)")
        print(f"  gpu M={Mg:.6f} ({t_gpu:.2f}s incl JIT)  dM={abs(Mg - Mr):.2e}")
        return

    # bench: grid = 4K x 3sub x seeds
    B = 3 * args.seeds
    subs = np.tile(np.repeat(np.arange(3), args.seeds), 4)  # per-K repeated below per launch
    rng = np.random.RandomState(7777)
    wall = 0.0
    allM, allS = [], []
    for Kv in KSCAN:
        U0n = rng.normal(size=(B, N, 4)).astype(np.float32)
        U0n /= np.linalg.norm(U0n, axis=2, keepdims=True)
        Uw = wp.from_numpy(U0n, dtype=wp.float32, device=dev)
        Sub = wp.from_numpy(np.repeat(np.arange(3, dtype=np.int32), args.seeds), dtype=wp.int32, device=dev)
        NPa = wp.from_numpy(np.repeat(np.array([120, 119, 0], np.int32), args.seeds), dtype=wp.int32, device=dev)
        outM = wp.zeros(B, dtype=wp.float32, device=dev)
        outOcc = wp.zeros((B, 24), dtype=wp.float32, device=dev)
        t0 = time.time()
        wp.launch(eng, dim=B, inputs=[Uw, Ppw, Sub, NPa, MC, kind_i, wp.float32(Kv), wp.float32(SIG),
                                      Gm, DTc, wp.int64(9000), outM, outOcc], device=dev)
        wp.synchronize()
        wall += time.time() - t0
        allM.append(outM.numpy())
        sh, _ = stats_from_occ(outOcc.numpy())
        allS.append(sh)
    M = np.concatenate(allM); S = np.concatenate(allS)
    print(f"BENCH kind={args.kind} device={dev} grid=4Kx3subx{args.seeds} B_total={4*B} wall={wall:.2f}s per-instance={wall/(4*B)*1000:.2f}ms")
    print(f"  M mean={M.mean():.4f} min={M.min():.3f} max={M.max():.3f} share mean={S.mean():.4f}")

if __name__ == "__main__":
    import warp as wp
    wp.init()
    eng = make_kernel(wp)
    main()
