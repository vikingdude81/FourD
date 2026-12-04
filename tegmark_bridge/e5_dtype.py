"""E5 — arithmetic-substrate invariance (dtype control).

Claim under test: form-hosting statistics are invariant to the float
precision of the bearer hardware, while SAME-SEED trajectories diverge
(chaos amplifies 1e-7 rounding). If true: entity identity lives above
trajectory identity; the form does not depend on the arithmetic that
instantiates it.
"""
import sys, os, json
import numpy as np
import torch

ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
from d1_autopsy import make_engine

phi = (1 + 5 ** 0.5) / 2
dodeca = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dodeca = np.c_[dodeca, np.zeros(20)]; dodeca /= np.linalg.norm(dodeca, axis=1)[:, None]
P = dodeca[:-1]
STEPS = 4000; ENT = 15

def run(P, seed, dtype):
    torch.manual_seed(seed); np.random.seed(seed % 2**31)
    eng = make_engine("cuda:0", 128, STEPS, P, "s3")
    if dtype == torch.float64:
        for k, v in list(vars(eng).items()):
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                setattr(eng, k, v.to(dtype))
    for _ in range(STEPS): eng.step()
    B = eng.hist_macro_basin[:, 1000:STEPS].cpu().numpy()
    occ = np.array([np.bincount(B[:, t], minlength=24) for t in range(B.shape[1])]).T.astype(float)
    p = occ / occ.sum(0, keepdims=True)
    p = p.sum(1) / p.shape[1]
    u = eng.u_t.cpu().numpy()
    lead_t = np.array([np.bincount(B[:, t], minlength=24).argmax() for t in range(B.shape[1])])
    return p, u, lead_t, B

def tv(a, b): return 0.5 * np.abs(a - b).sum()

out = []
per_seed = {}
for seed in (9201, 9202, 9203):
    p32, u32, l32, B32 = run(P, seed, torch.float32)
    p64, u64, l64, B64 = run(P, seed, torch.float64)
    traj = np.arccos(np.clip((u32 * u64).sum(1), -1, 1)).mean()
    agree = float((B32 == B64).mean())  # per-agent basin agreement over final window
    per_seed[seed] = dict(
        tv_cross=float(tv(p32, p64)),
        share32=float(p32[ENT]), share64=float(p64[ENT]),
        lead32=int(np.bincount(l32).argmax()),
        lead64=int(np.bincount(l64).argmax()),
        traj_sep_rad=float(traj), basin_agree=agree)
    print("seed", seed, per_seed[seed], flush=True)

# seed-to-seed TV within fp32 (the ordinary seed band, for reference)
p32s = [run(P, s, torch.float32)[0] for s in (9204, 9205)]
band = [float(tv(p32s[0], p32s[1]))]
print("seed-band TV (9204 vs 9205, fp32):", band)
json.dump({"per_seed": {str(k): v for k, v in per_seed.items()}, "seed_band": band},
          open(os.path.join(ROOT, "tegmark_bridge/outputs/e5_dtype.json"), "w"), indent=1)
print("WROTE e5_dtype.json")
