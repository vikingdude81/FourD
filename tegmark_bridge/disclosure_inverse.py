"""PRIORITY-2 / Disclosure: infer a withheld form from multiple incomplete
grid-views, and PREDICT a new withheld interface (the inverse of E8).

Setup: an 8-substrate library (full600, anti12, del1_s1/s2/s3, dodeca20,
dodeca19, del1_s4-NEW). Four fixed measuring grids G1..G4 (identity + three
prespecified rotations). Observations of a target substrate come from grids
G1,G2,G3 (seed 9201); G4 is WITHHELD.

Inference agent (model-based, no labels): it owns the library geometries and
the simulator but NOT the target label. It simulates each candidate on
G1,G2,G3 with a DIFFERENT seed (9202 -> cross-seed generalization, not
run-matching), picks argmin sum of TV distances, then PREDICTS the withheld
G4 view from its chosen candidate and is scored against the real G4 view.

PRE-REGISTERED VERDICTS (fixed before scoring):
 D1 IDENTIFICATION: exact-label ID correct for >= 6/8 targets using 3 views.
 D2 HELD-OUT PREDICTION: mean TV(pred, true G4) <= 0.50 * mean TV of the
    library-mean baseline prediction.
 D3 MULTIPLE OBSERVERS: mean held-out TV using 3-view fit < using 1-view
    (G1 only) fit for >= 6/8 targets.
Del1_s4 is the unseen-form probe: correct behaviour is to pick the nearest
library analogue (a del1 twin) and still predict G4 well.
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
dels = {s: int(np.random.RandomState(100 + s).randint(120)) for s in (1, 2, 3, 4)}
phi = (1 + 5 ** 0.5) / 2
dod = np.array(
    [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)] +
    [[0, s1/phi, s2*phi] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1/phi, s2*phi, 0] for s1 in (-1, 1) for s2 in (-1, 1)] +
    [[s1*phi, 0, s2/phi] for s1 in (-1, 1) for s2 in (-1, 1)], float)
dod = np.c_[dod, np.zeros(20)]; dod /= np.linalg.norm(dod, axis=1)[:, None]
key = {tuple(np.round(v, 6)): i for i, v in enumerate(V600)}
pairs = [(i, key[tuple(np.round(-V600[i], 6))]) for i in range(120)
         if i < key[tuple(np.round(-V600[i], 6))]]
pick = np.random.RandomState(17).choice(60, 12, replace=False)
anti_idx = np.sort(np.array([x for p in pick for x in pairs[p]]))
LIB = {"full": V600, "anti12": drop(V600, anti_idx),
       "del1_s1": drop(V600, [dels[1]]), "del1_s2": drop(V600, [dels[2]]),
       "del1_s3": drop(V600, [dels[3]]), "del1_s4": drop(V600, [dels[4]]),
       "dodeca20": dod, "dodeca19": dod[:-1]}

def block_rot(angle, a, b):
    R = np.eye(4)
    R[a, a] = R[b, b] = np.cos(angle); R[a, b] = -np.sin(angle); R[b, a] = np.sin(angle)
    return R
rng = np.random.RandomState(999)
GRIDS = [None]  # G1 identity
for (a1, a2) in [(0.5, 1.1), (1.9, 0.4), (2.6, 2.2)]:
    R = block_rot(a1, 0, 1) @ block_rot(a2, 2, 3)
    GRIDS.append(R)

def view(P, grid_idx, seed):
    torch.manual_seed(seed)
    eng = make_engine(DEV, N, STEPS, P, "s3")
    if GRIDS[grid_idx] is not None:
        eng.macro_centers = eng.macro_centers @ torch.tensor(
            GRIDS[grid_idx], dtype=eng.macro_centers.dtype, device=eng.macro_centers.device).T
    for t in range(1, STEPS):
        eng.step()
    B = eng.hist_macro_basin[:, FIRST:]
    B = B.cpu().numpy() if hasattr(B, "cpu") else np.asarray(B)
    p = np.bincount(B.reshape(-1), minlength=24).astype(np.float64)
    return p / p.sum()

def tv(p, q): return 0.5 * np.abs(p - q).sum()

OBS = {}   # target -> grid -> view (seed 9201)
SIM = {}   # candidate -> grid -> view (seed 9202)
for name, P in LIB.items():
    OBS[name] = [view(P, g, 9201) for g in range(4)]
    SIM[name] = [view(P, g, 9202) for g in range(4)]
    print("views done:", name, flush=True)

meanpred = np.mean([SIM[n][3] for n in LIB], axis=0)
out = {}
for tgt in LIB:
    fit3 = {c: sum(tv(OBS[tgt][k], SIM[c][k]) for k in range(3)) for c in LIB}
    fit1 = {c: tv(OBS[tgt][0], SIM[c][0]) for c in LIB}
    id3 = min(fit3, key=fit3.get); id1 = min(fit1, key=fit1.get)
    out[tgt] = {"id3": id3, "id1": id1,
                "tv3": tv(SIM[id3][3], OBS[tgt][3]),
                "tv1": tv(SIM[id1][3], OBS[tgt][3]),
                "tv_mean": tv(meanpred, OBS[tgt][3]),
                "margin": (sorted(fit3.values())[1] - sorted(fit3.values())[0])}
    print(tgt, "->", json.dumps(out[tgt]), flush=True)

d1 = sum(out[t]["id3"] == t for t in LIB)
d2 = np.mean([out[t]["tv3"] for t in LIB]) <= 0.5 * np.mean([out[t]["tv_mean"] for t in LIB])
d3 = sum(out[t]["tv3"] < out[t]["tv1"] for t in LIB) >= 6
print(f"D1 ID3v3: {d1}/8 (gate 6/8) | D2 heldout<=0.5x mean-pred: {d2} | D3 3views>1view: {d3}/8")
json.dump(out, open(os.path.join(ROOT, "tegmark_bridge", "outputs", "disclosure_inverse.json"), "w"), indent=1)
