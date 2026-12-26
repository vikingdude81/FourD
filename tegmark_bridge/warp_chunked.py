"""Chunked-epoch launcher: batched engine runs with per-step updates batched.

Instead of one thread running 3000 sequential steps (Vicsek's 8-scan top-8
chain latency kills latency hiding), launch per-step updates batched over
instances in a modest number of epoch launches. Traffic: N*4 f32 per
instance per epoch = 2KB -> 3000 epochs x 1440 insts ~ 8.8GB, ~0.2s DRAM.

Engines: K (mean-field) and V (Vicsek top-8), per-instance substrates.
"""
import argparse, time
import numpy as np

N, STEPS, FIRST = 128, 3000, 500
DT, GAMMA, SIG = 0.05, 0.35, 0.15
KSCAN = (0.0, 0.1, 0.5, 1.0)

from warp_engines import build_P, build_MC, numpy_ref, stats_from_occ

def make_kernels(wp):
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
    def step_k(Uw: wp.array(dtype=wp.float32, ndim=3),
               m: wp.array(dtype=wp.float32, ndim=2),          # (B,4) precomputed
               Pp: wp.array(dtype=wp.float32, ndim=3),
               Sub: wp.array(dtype=wp.int32), NParr: wp.array(dtype=wp.int32),
               K: wp.float32, sig: wp.float32, Gm: wp.float32, DTc: wp.float32,
               seed0: wp.int64, t: wp.int32,
               out: wp.array(dtype=wp.float32, ndim=3)):        # (B,N,4) new U
        i = wp.tid()
        b = i // N
        i = i % N
        ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
        mx = m[b, 0]; my = m[b, 1]; mz = m[b, 2]; mw = m[b, 3]
        d = mx * ui + my * vi + mz * wi + mw * xi
        dx = K * (mx - d * ui); dy = K * (my - d * vi)
        dz = K * (mz - d * wi); dw = K * (mw - d * xi)
        NPb = NParr[b]
        if NPb > 0:
            si = Sub[b]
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
        out[b, i, 0] = nx / L; out[b, i, 1] = ny / L; out[b, i, 2] = nz2 / L; out[b, i, 3] = nw / L

    @wp.kernel
    def mean_k(Uw: wp.array(dtype=wp.float32, ndim=3),
               m: wp.array(dtype=wp.float32, ndim=2),
               atomic_m: wp.array(dtype=wp.vec4f)):
        i = wp.tid()
        b = i // N
        i = i % N
        wp.atomic_add(atomic_m, b, wp.vec4f(Uw[b, i, 0], Uw[b, i, 1], Uw[b, i, 2], Uw[b, i, 3]))

    @wp.kernel
    def scale_m(atomic_m: wp.array(dtype=wp.vec4f), m: wp.array(dtype=wp.float32, ndim=2)):
        b = wp.tid()
        v = atomic_m[b]
        m[b, 0] = v[0] / wp.float32(N); m[b, 1] = v[1] / wp.float32(N)
        m[b, 2] = v[2] / wp.float32(N); m[b, 3] = v[3] / wp.float32(N)

    @wp.kernel
    def step_v(Uw: wp.array(dtype=wp.float32, ndim=3),
               Pp: wp.array(dtype=wp.float32, ndim=3),
               Sub: wp.array(dtype=wp.int32), NParr: wp.array(dtype=wp.int32),
               K: wp.float32, sig: wp.float32, Gm: wp.float32, DTc: wp.float32,
               seed0: wp.int64, t: wp.int32,
               out: wp.array(dtype=wp.float32, ndim=3)):
        i = wp.tid()
        b = i // N
        i = i % N
        ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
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
        NPb = NParr[b]
        if NPb > 0:
            si = Sub[b]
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
        out[b, i, 0] = nx / L; out[b, i, 1] = ny / L; out[b, i, 2] = nz2 / L; out[b, i, 3] = nw / L

    @wp.kernel
    def measure_k(Uw: wp.array(dtype=wp.float32, ndim=3),
                  atomic_m: wp.array(dtype=wp.vec4f)):
        i = wp.tid()
        b = i // N
        i = i % N
        wp.atomic_add(atomic_m, b, wp.vec4f(Uw[b, i, 0], Uw[b, i, 1], Uw[b, i, 2], Uw[b, i, 3]))

    @wp.kernel
    def occ_k(Uw: wp.array(dtype=wp.float32, ndim=3),
              MC: wp.array(dtype=wp.float32, ndim=2),
              outOcc: wp.array(dtype=wp.float32, ndim=1)):
        i = wp.tid()
        b = i // N
        i = i % N
        ui = Uw[b, i, 0]; vi = Uw[b, i, 1]; wi = Uw[b, i, 2]; xi = Uw[b, i, 3]
        bestc = wp.int32(0); bs = wp.float32(-10.0)
        for k in range(24):
            s = ui * MC[k, 0] + vi * MC[k, 1] + wi * MC[k, 2] + xi * MC[k, 3]
            if s > bs:
                bs = s; bestc = k
        wp.atomic_add(outOcc, b * 24 + bestc, wp.float32(1.0))

    @wp.kernel
    def accum_m(am: wp.array(dtype=wp.vec4f), msum: wp.array(dtype=wp.float32)):
        b = wp.tid()
        v = am[b]
        nv = wp.length(v) / wp.float32(N)
        msum[b] = msum[b] + nv

    return step_k, mean_k, scale_m, step_v, measure_k, occ_k, accum_m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--kind", choices=["K", "V"], default="V")
    ap.add_argument("--seeds", type=int, default=48)
    args = ap.parse_args()

    import warp as wp
    wp.init()
    dev = args.device
    step_k, mean_k, scale_m, step_v, measure_k, occ_k, accum_m = make_kernels(wp)
    Ppad, Vfull, Vdel = build_P()
    MCn = build_MC()
    MC = wp.from_numpy(MCn, dtype=wp.float32, device=dev)
    Ppw = wp.from_numpy(Ppad, dtype=wp.float32, device=dev)
    Gm = wp.float32(GAMMA); DTc = wp.float32(DT)

    B = 3 * args.seeds
    U = np.zeros((B, N, 4), np.float32)
    subs_all = np.repeat(np.arange(3, dtype=np.int32), args.seeds)
    npa_all = np.repeat(np.array([120, 119, 0], np.int32), args.seeds)
    tot_wall, tot_inst = 0.0, 0
    allM, allS = [], []
    for Kv in KSCAN:
        rng = np.random.RandomState(7777)
        U0 = rng.normal(size=(B, N, 4)).astype(np.float32)
        U0 /= np.linalg.norm(U0, axis=2, keepdims=True)
        UwA = wp.from_numpy(U0.copy(), dtype=wp.float32, device=dev)
        UwB = wp.zeros((B, N, 4), dtype=wp.float32, device=dev)
        Sub = wp.from_numpy(subs_all, dtype=wp.int32, device=dev)
        NPa = wp.from_numpy(npa_all, dtype=wp.int32, device=dev)
        am = wp.zeros(B, dtype=wp.vec4f, device=dev)
        mA = wp.zeros((B, 4), dtype=wp.float32, device=dev)
        msum = wp.zeros(B, dtype=wp.float32, device=dev)
        outOcc = wp.zeros(B * 24, dtype=wp.float32, device=dev)
        t0 = time.time()
        cur, nxt = UwA, UwB
        for t in range(STEPS):
            if args.kind == "K":
                am.zero_()
                wp.launch(mean_k, dim=B * N, inputs=[cur, mA, am], device=dev)
                wp.launch(scale_m, dim=B, inputs=[am, mA], device=dev)
                wp.launch(step_k, dim=B * N, inputs=[cur, mA, Ppw, Sub, NPa,
                                wp.float32(Kv), wp.float32(SIG), Gm, DTc, wp.int64(9000), t, nxt], device=dev)
            else:
                wp.launch(step_v, dim=B * N, inputs=[cur, Ppw, Sub, NPa,
                                wp.float32(Kv), wp.float32(SIG), Gm, DTc, wp.int64(9000), t, nxt], device=dev)
            cur, nxt = nxt, cur
            if t >= FIRST:
                am.zero_()
                wp.launch(measure_k, dim=B * N, inputs=[cur, am], device=dev)
                wp.launch(accum_m, dim=B, inputs=[am, msum], device=dev)
                wp.launch(occ_k, dim=B * N, inputs=[cur, MC, outOcc], device=dev)
        wp.synchronize()
        dt = time.time() - t0
        tot_wall += dt; tot_inst += B
        n_meas = STEPS - FIRST
        Mv = (msum.numpy() / n_meas)
        sh, _ = stats_from_occ(outOcc.numpy().reshape(B, 24))
        allM.append(Mv); allS.append(sh)
        print(f"  K={Kv}: {dt:.2f}s B={B}")
    M = np.concatenate(allM); S = np.concatenate(allS)
    print(f"CHUNKED kind={args.kind} dev={dev} grid=4Kx3subx{args.seeds} B_total={tot_inst} wall={tot_wall:.2f}s per-instance={tot_wall/tot_inst*1000:.2f}ms")
    print(f"  M mean={M.mean():.4f} min={M.min():.3f} max={M.max():.3f} share mean={S.mean():.4f}")

if __name__ == "__main__":
    main()
