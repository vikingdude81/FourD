"""E12b: Vicsek noise-type x fatigue-steering (pre-reg E12b_PREREG.md).
Faithful to arXiv 2611.33988 Eqs 1-3; arms: normal (lam=1), fatigue
(depleting alignment gain), null (lam frozen at fatigue arm's time-mean).
Cell-list neighbor search; one process = one seed/noise/arm; JSONL out.
"""
import argparse, json, time
import numpy as np

TWO_PI = 2 * np.pi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--noise", choices=["in", "ex"], required=True)
    ap.add_argument("--arm", choices=["normal", "fatigue", "null"], required=True)
    ap.add_argument("--rhos", type=float, nargs="+",
                    default=[0.5, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0])
    ap.add_argument("--L", type=int, default=40)
    ap.add_argument("--burn", type=int, default=20000)
    ap.add_argument("--sample", type=int, default=40000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    Lc = a.L  # R=1
    shifts = [(-1, -1), (0, -1), (1, -1), (-1, 0), (0, 0), (1, 0),
              (-1, 1), (0, 1), (1, 1)]
    eta = 0.4 if a.noise == "in" else 0.6

    def sim(N, lam_fixed=None, record_lam=False, force_arm=None):
        arm = force_arm or a.arm
        pos = rng.random((N, 2)) * a.L
        th = rng.random(N) * np.pi * 2
        lam = np.ones(N) if arm == "normal" else (
            lam_fixed.copy() if arm == "null" else np.ones(N))
        vx = np.cos(th); vy = np.sin(th)
        phi = []
        lam_hist = np.zeros(N)
        for step in range(a.burn + a.sample):
            cx = (pos.astype(np.int64)) % Lc
            cid = cx[:, 0] + cx[:, 1] * Lc
            order = np.argsort(cid, kind="stable")
            sc = cid[order]
            counts = np.bincount(sc, minlength=Lc * Lc)
            starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
            svx = np.zeros(N); svy = np.zeros(N); nk = np.zeros(N, np.int64)
            for (dx, dy) in shifts:  # local list defined in main()
                tc = ((cid % Lc + dx) % Lc) + ((cid // Lc + dy) % Lc) * Lc
                ct = counts[tc]
                # for each particle p, gather members of target cell tc[p]
                i = np.repeat(np.arange(N), ct)
                block_start = np.cumsum(ct) - ct
                local = np.arange(i.size) - np.repeat(block_start, ct)
                j = order[np.repeat(starts[tc], ct) + local]
                # exact radius filter (cell block over-covers corners)
                ddx = pos[i, 0] - pos[j, 0]
                ddy = pos[i, 1] - pos[j, 1]
                ddx -= a.L * np.round(ddx / a.L)
                ddy -= a.L * np.round(ddy / a.L)
                keep = (ddx * ddx + ddy * ddy) <= 1.0
                i, j = i[keep], j[keep]
                np.add.at(svx, i, vx[j]); np.add.at(svy, i, vy[j])
                np.add.at(nk, i, 1)
            # extrinsic: add eta*u_i to each received neighbor velocity
            if a.noise == "ex":
                ang = rng.random(N) * np.pi * 2
                ux = np.cos(ang); uy = np.sin(ang)
                svx = svx + eta * nk * ux
                svy = svy + eta * nk * uy
                target = np.arctan2(svy, svx)
            else:
                target = np.arctan2(svy, svx)
            has = nk > 0
            dth = (target[has] - th[has] + np.pi) % (np.pi * 2) - np.pi
            if a.noise == "in":
                newth = th[has] + lam[has] * dth + \
                        eta * (rng.random(dth.size) * 2 - 1) * np.pi
            else:
                newth = th[has] + lam[has] * dth
            th[has] = newth
            if arm == "fatigue":
                usage = np.abs(lam[has] * dth)
                lam[has] = np.clip(lam[has] - 0.0003 * usage
                                   + 0.0003 * (1 - lam[has]), 0.0, 1.0)
            th = th % (np.pi * 2)
            vx = np.cos(th); vy = np.sin(th)
            pos += np.stack([vx, vy], 1)
            pos %= a.L
            if step >= a.burn and step % 20 == 0:
                phi.append(np.hypot(vx.sum(), vy.sum()) / N)
                if record_lam:
                    lam_hist += lam
        ph = np.array(phi)
        lm = (lam_hist / ((a.sample // 20) + 1)) if record_lam else None
        return ph.mean(), ph.std(), lm

    for rho in a.rhos:
        N = int(round(rho * a.L * a.L))
        t0 = time.time()
        lam_fixed = None
        if a.arm == "null":
            # calibrate: run fatigue coupling once to get per-particle mean lam
            _, _, lm = sim(N, record_lam=True, force_arm="fatigue")
            lam_fixed = np.sort(lm)
        phi_m, phi_s, _ = sim(N, lam_fixed=lam_fixed,
                              record_lam=False)
        rec = {"seed": a.seed, "noise": a.noise, "arm": a.arm, "rho": rho,
               "N": N, "L": a.L, "phi_mean": float(phi_m),
               "phi_std": float(phi_s), "secs": round(time.time() - t0, 1)}
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec))

if __name__ == "__main__":
    main()
