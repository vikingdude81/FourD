#!/usr/bin/env python3
"""D12c reproduction: exhaustive search for weighted-K7 isospectral PAIRS.

Target (per ChatGPT review artifact claim, 2026-12-15): two distinct LABELED
weighted complete graphs on 7 vertices, positive integer weights, whose
Laplacians L = D - W have identical characteristic polynomials (=> isospectral),
while mixed traces m_k = tr(L^k D), k=1..4, differ.

Method (exact integer arithmetic throughout, no floats):
  weight w_e = 1 + x_e, x_e in {1,2} on a support subgraph H (the +extra edges).
  degree_i = 6 + extra_i; require sorted degrees == (7,7,7,8,8,8,9) as in the
  review example (total extra = 11, per-node extra 1..3, so H covers all nodes,
  Delta_H <= 3). For each H enumerate x_e in {1,2} via backtrack with node caps.
  Key = char-poly coefficients of L via Newton's identities from tr(L^k), k=1..7.
  Pair found = same key, different labeled W, different (m1..m4).

Parallel: subsets of 21 edges split into 12 chunks (multiprocessing).
Output: stdout log + iso_pairs.json on completion.
"""
import itertools, json, sys, time
from multiprocessing import Pool

N = 7
EDGES = list(itertools.combinations(range(N), 2))
E = len(EDGES)  # 21
NODE_EDGES = [[i for i, (u, v) in enumerate(EDGES) if u == k or v == k] for k in range(N)]
TARGET_DEG = (7, 7, 7, 8, 8, 8, 9)
TOTAL_EXTRA = 6  # endpoint extras sum to (54-42)=12 -> edge extras sum = 6 (I first wrote 11 from a bad degree sum: 7*3+8*3+9=54, not 64)

def mat_mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(N)) for j in range(N)] for i in range(N)]

def analyze(Wflat, deg):
    # L = diag(deg) - W
    L = [[(deg[i] if i == j else 0) - Wflat[i * N + j] for j in range(N)] for i in range(N)]
    tr = [0] * 8
    P = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    for k in range(1, 8):
        P = mat_mul(P, L)
        tr[k] = P[0][0] + P[1][1] + P[2][2] + P[3][3] + P[4][4] + P[5][5] + P[6][6]
    c = [0] * 8
    c[0] = 1
    for k in range(1, 8):
        s = tr[k]
        for j in range(1, k):
            s += c[j] * tr[k - j]
        c[k] = -s // k
        assert -s % k == 0
    # mixed traces m_k = tr(L^k D) = sum_i deg_i * (L^k)_ii
    Pk = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    m = []
    for k in range(1, 5):
        Pk = mat_mul(Pk, L)
        m.append(sum(deg[i] * Pk[i][i] for i in range(N)))
    return tuple(c[1:]), tuple(m)

def worker(subset_range):
    lo, hi = subset_range
    out = []  # (key, Wflat tuple, m tuple, wmultiset, deg tuple)
    for s in range(lo, hi):
        x = s
        chosen = []
        while x:
            b = x & -x
            chosen.append(b.bit_length() - 1)
            x ^= b
        ne = len(chosen)
        if not (4 <= ne <= TOTAL_EXTRA):
            continue
        # H must cover all nodes and Delta_H <= 3
        cnt = [0] * N
        ok = True
        for eidx in chosen:
            u, v = EDGES[eidx]
            cnt[u] += 1; cnt[v] += 1
            if cnt[u] > 3 or cnt[v] > 3:
                ok = False; break
        if not ok or any(c == 0 for c in cnt):
            continue
        # backtrack extras 1|2 with node caps 3, total extra 11
        Wf = [0] * (N * N)
        for a in range(N):
            for b in range(a + 1, N):
                Wf[a * N + b] = Wf[b * N + a] = 1  # K7: EVERY edge has base weight 1
        caps_extra = [3] * N  # remaining extra budget per node (extra_i >=1 enforced by coverage + final degree check)
        chosen_edges = [EDGES[e] for e in chosen]
        def bt(i, used):
            if used > TOTAL_EXTRA:
                return
            if i == len(chosen_edges):
                if used != TOTAL_EXTRA:
                    return
                extra = [0] * N
                deg = [0] * N
                for a in range(N):
                    for b in range(a + 1, N):
                        w = Wf[a * N + b]
                        extra[a] += w - 1; extra[b] += w - 1
                deg = [6 + extra[i] for i in range(N)]
                if tuple(sorted(deg)) != TARGET_DEG:
                    return
                key, m = analyze(Wf, deg)
                wm = tuple(sorted(Wf[i * N + j] for i in range(N) for j in range(i + 1, N)))
                out.append((key, tuple(Wf), m, wm, tuple(deg)))
                return
            (u, v) = chosen_edges[i]
            rem = len(chosen_edges) - i - 1
            # x = 1
            if caps_extra[u] >= 1 and caps_extra[v] >= 1:
                Wf[u * N + v] = Wf[v * N + u] = 2
                caps_extra[u] -= 1; caps_extra[v] -= 1
                if used + 1 + rem >= TOTAL_EXTRA:
                    bt(i + 1, used + 1)
                caps_extra[u] += 1; caps_extra[v] += 1
                Wf[u * N + v] = Wf[v * N + u] = 1
            # x = 2
            if caps_extra[u] >= 2 and caps_extra[v] >= 2:
                Wf[u * N + v] = Wf[v * N + u] = 3
                caps_extra[u] -= 2; caps_extra[v] -= 2
                if used + 2 + rem >= TOTAL_EXTRA:
                    bt(i + 1, used + 2)
                caps_extra[u] += 2; caps_extra[v] += 2
                Wf[u * N + v] = Wf[v * N + u] = 1
        bt(0, 0)
    return out

def main():
    t0 = time.time()
    CH = 12
    step = (1 << E) // CH
    ranges = [(i * step, (i + 1) * step if i < CH - 1 else (1 << E)) for i in range(CH)]
    with Pool(CH) as p:
        parts = p.map(worker, ranges)
    recs = [r for part in parts for r in part]
    print(f"candidates passing degree filter: {len(recs)}  ({time.time()-t0:.1f}s)", flush=True)
    bykey = {}
    for key, Wf, m, wm, deg in recs:
        bykey.setdefault((key, wm), []).append((Wf, m, deg))
    pairs = []
    for k, lst in bykey.items():
        key_cp, wm = k
        if len(lst) < 2:
            continue
        for a, b in itertools.combinations(lst, 2):
            if a[0] != b[0] and a[1] != b[1]:
                pairs.append({
                    "key_charpoly": list(key_cp),
                    "wmultiset": list(wm),
                    "A": [list(a[0][i*N:(i+1)*N]) for i in range(N)],
                    "B": [list(b[0][i*N:(i+1)*N]) for i in range(N)],
                    "degA": list(a[2]), "degB": list(b[2]),
                    "mixA": list(a[1]), "mixB": list(b[1]),
                })
    print(f"keys with >=2 graphs: {sum(1 for l in bykey.values() if len(l)>=2)}; PAIRS with differing mixed traces: {len(pairs)}", flush=True)
    # also report near-pairs (same spectrum, same m1..m2, differ m3/m4) separately
    strong = [p for p in pairs if p["mixA"][:2] == p["mixB"][:2]]
    print(f"strong pairs (m1,m2 equal; m3 or m4 differ): {len(strong)}", flush=True)
    with open("iso_pairs.json", "w") as f:
        json.dump({"n_recs": len(recs), "pairs": pairs[:50], "strong": strong[:50]}, f, indent=1)
    for p in strong[:5]:
        print("STRONG:", json.dumps(p), flush=True)
    print(f"DONE {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
