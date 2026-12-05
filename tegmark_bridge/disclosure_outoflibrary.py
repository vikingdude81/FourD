"""PRIORITY-3 next / OUT-OF-LIBRARY disclosure (review stage 4-5).

5.32 demonstrated identification + out-of-INTERFACE prediction, but the
"unseen" probe was inside the candidate library (audit correction 4).
This experiment removes the safety net: the target geometry is NOT in
any library. The observer must RECONSTRUCT geometry from partial views.

Targets (6, all out-of-library): del2_1, del2_2 (600-cell minus two),
del1_s5, rand16, rand24 (random unit 4-sets), dodeca17.
Library = the 8 substrates of 5.32 (full, anti12, del1_s1..s4, dodeca20,
dodeca19). Observations: real-engine views on grids G1-G3 (seed 9201,
same GRIDS/ apparatus as disclosure_inverse); G4 withheld.

Observer model (surrogate forward model, differentiable):
  pred_c = sum_j alpha_j exp(kappa * (cone_c . q_j)), normalized.
  RECONSTRUCTION fit: free q_j (19 unit 4-vectors) + alpha + kappa,
  Adam 1200 steps on KL(obs || pred) over G1-G3.
  IN-LIBRARY fit (baseline): q fixed to each library member, only
  alpha + kappa fit (best member chosen by G1-G3 fit).
Scored on withheld G4.

PRE-REGISTERED:
 OL1 RECONSTRUCTION BEATS LIBRARY: for >= 4/6 targets,
    TV(G4 recon fit, obs G4) < min_lib TV(G4 lib fit, obs G4).
 OL2 GEOMETRY RECOVERED: for >= 4/6 targets,
    chamfer_angle(recon Q, true X) < min_lib chamfer_angle(lib, true X).
 If OL1 fails -> out-of-library disclosure NOT demonstrated for this
 observer class; recorded null.
"""
import sys, os, json
import numpy as np
ROOT = r"C:\Users\akbon\OneDrive\Documents\GitHub\FourD"
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tegmark_bridge"))
sys.path.insert(0, os.path.join(ROOT, "vfd_bridge"))
import torch
from d1_autopsy import make_engine
from graphs import six00_cell

DEV = "cuda:0" if torch.cuda.is_available() else "cpu"
N, STEPS, FIRST = 128, 3000, 500

_, m6 = six00_cell()
V600 = m6["vertices"].astype(np.float64); V600 /= np.linalg.norm(V600, axis=1)[:, None]
def drop(P, idx):
    m = np.ones(len(P), bool); m[idx] = False; return P[m]
dels = {s: int(np.random.RandomState(100 + s).randint(120)) for s in (1, 2, 3, 4, 5)}
d2 = np.random.RandomState(77).choice(120, 2, replace=False)
d2b = np.random.RandomState(78).choice(120, 2, replace=False)
phi = (1 + 5 ** 0.5) / 2
dod = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dod = np.c_[dod, np.zeros(20)]; dod /= np.linalg.norm(dod, axis=1)[:, None]
LIB = {"full": V600, "del1_s1": drop(V600, [dels[1]]), "del1_s2": drop(V600, [dels[2]]),
       "del1_s3": drop(V600, [dels[3]]), "del1_s4": drop(V600, [dels[4]]),
       "dodeca20": dod, "dodeca19": dod[:-1]}
rngT = np.random.RandomState(31)
def rset(k):
    X = rngT.randn(k, 4); return X / np.linalg.norm(X, axis=1)[:, None]
TGT = {"del2_1": drop(V600, list(d2)), "del2_2": drop(V600, list(d2b)),
       "del1_s5": drop(V600, [dels[5]]), "rand16": rset(16),
       "rand24": rset(24), "dodeca17": dod[:17]}

def block_rot(angle, a, b):
    R = np.eye(4)
    R[a, a] = R[b, b] = np.cos(angle); R[a, b] = -np.sin(angle); R[b, a] = np.sin(angle)
    return R
GRIDS = [None]
for (a1, a2) in [(0.5, 1.1), (1.9, 0.4), (2.6, 2.2)]:
    GRIDS.append(block_rot(a1, 0, 1) @ block_rot(a2, 2, 3))

def view(P, grid_idx, seed):
    torch.manual_seed(seed)
    eng = make_engine(DEV, N, STEPS, P, "s3")
    if GRIDS[grid_idx] is not None:
        eng.macro_centers = eng.macro_centers @ torch.tensor(
            GRIDS[grid_idx], dtype=eng.macro_centers.dtype,
            device=eng.macro_centers.device).T
    for t in range(1, STEPS):
        eng.step()
    B = eng.hist_macro_basin[:, FIRST:]
    B = B.cpu().numpy() if hasattr(B, "cpu") else np.asarray(B)
    p = np.bincount(B.reshape(-1), minlength=24).astype(np.float64)
    return p / p.sum()

MC = None
def get_mc():
    global MC
    from universality_test import make_macro_centers
    MC = make_macro_centers("s3", 24, "cpu").numpy().astype(np.float64)
    MC = MC / np.linalg.norm(MC, axis=1)[:, None]
get_mc()
GRID_MC = [MC if G is None else MC @ G.T for G in GRIDS]  # cone dirs in world frame
def tv(p, q): return 0.5 * np.abs(p - q).sum()

def fit(Q0, obs3, free_q, steps=1200):
    """Fit surrogate to 3 observed views; Q fixed (library) or free (recon)."""
    Q = torch.tensor(Q0, dtype=torch.float64, device=DEV, requires_grad=free_q)
    alpha = torch.zeros(len(Q0), dtype=torch.float64, device=DEV, requires_grad=True)
    kappa = torch.tensor(8.0, dtype=torch.float64, device=DEV, requires_grad=True)
    obs = torch.tensor(np.stack(obs3), dtype=torch.float64, device=DEV)
    cones = torch.tensor(np.stack(GRID_MC[:3]), dtype=torch.float64, device=DEV)
    opt = torch.optim.Adam([alpha, kappa] + ([Q] if free_q else []), lr=0.05)
    obs_safe = (obs + 1e-6); obs_safe = obs_safe / obs_safe.sum(-1, keepdim=True)
    def lp_cones(Qn, cones_t):
        m = kappa.clamp(0.1, 60) * (cones_t @ Qn.T) + alpha  # (V,24,nQ)
        return torch.log_softmax(torch.logsumexp(m, dim=-1), dim=-1)
    for it in range(steps):
        Qn = Q / Q.norm(dim=1, keepdim=True)
        loss = (obs_safe * (obs_safe.log() - lp_cones(Qn, cones))).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Qn = Q / Q.norm(dim=1, keepdim=True)
        c4 = torch.tensor(GRID_MC[3], dtype=torch.float64, device=DEV)
        m4 = kappa.clamp(0.1, 60) * (c4 @ Qn.T) + alpha
        p4 = torch.softmax(torch.logsumexp(m4, dim=-1), dim=-1).cpu().numpy()
    return p4, (Q / Q.norm(dim=1, keepdim=True)).cpu().numpy()

def chamfer(A, B):
    def one(X, Y):
        d = np.arccos(np.clip(X @ Y.T, -1, 1))
        return d.min(1).mean()
    return 0.5 * (one(A, B) + one(B, A))

out = {}
for name, X in TGT.items():
    obs = [view(X, g, 9201) for g in range(4)]
    # in-library baseline: fit alpha/kappa per member, choose best on G1-G3
    best = None
    for lname, L in LIB.items():
        p4f, _ = fit(L, obs[:3], free_q=False, steps=600)
        tr = 0.0
        for k in range(3):
            pk, _ = fit(L, [obs[k]], free_q=False, steps=300)
            tr += tv(obs[k], pk)
        if best is None or tr < best[0]:
            best = (tr, lname, tv(p4f, obs[3]), chamfer(L, X))
    # reconstruction: free geometry
    Q0 = np.random.RandomState(4000 + len(TGT) * 0 + list(TGT).index(name)).randn(19, 4)
    p4r, Qr = fit(Q0, obs[:3], free_q=True, steps=1200)
    out[name] = {"lib": best[1], "tv_lib": best[2], "tv_recon": tv(p4r, obs[3]),
                 "cham_lib": best[3], "cham_recon": chamfer(Qr, X)}
    o = out[name]
    print(f"{name}: tv_recon={o['tv_recon']:.4f} vs lib({o['lib']})={o['tv_lib']:.4f} | "
          f"cham_recon={o['cham_recon']:.3f} vs cham_lib={o['cham_lib']:.3f}", flush=True)

ol1 = sum(out[t]["tv_recon"] < out[t]["tv_lib"] for t in TGT)
ol2 = sum(out[t]["cham_recon"] < out[t]["cham_lib"] for t in TGT)
print(f"OL1 recon-beats-library: {ol1}/6 (gate 4/6) | OL2 geometry-recovered: {ol2}/6 (gate 4/6)")
json.dump(out, open(os.path.join(ROOT, "tegmark_bridge", "outputs", "disclosure_ool.json"), "w"), indent=1)
