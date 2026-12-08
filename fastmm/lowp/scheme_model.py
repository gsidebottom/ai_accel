#!/usr/bin/env python3
"""Cost model of a fused level <m x k x n : r> (mlx_fused) on one Linear call A W^T (A: M x K,
W: N x K, C: M x N, BF16), fitted to the single-call measurements (mlx_onecall.py logs):

    t = a * rho * t_mlx + bytes / BW

rho = r bm bk bn / (M K N) (the products kept, padded blocks counted), t_mlx = MLX's own product,
bytes = 2 (A + W + C) + the factors and products the passes write and read, 2 r (bm bk + bk bn +
bm bn) = 2 rho (n A + m W + k C) without padding - which is also the call's extra peak memory.
So the extra pass time and the extra memory are the same quantity: a format pays only where
(1 - rho) a t_mlx exceeds rho (n A + m W + k C) / BW.

  scheme_model.py fit LOG...              fit a and BW, per-point residuals
  scheme_model.py rank LOG...             every orientation of every format of Perminov's catalog
                                          (best rank over ZT, Z, Q) per measured shape: the
                                          speed / extra-memory frontier and D48's point
  scheme_model.py predict LOG...          measured against predicted speedup per point
"""
import itertools
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATUS = os.path.join(HERE, "..", "..", "perminov_cache", "repo", "schemes", "status.json")
FIXED = {"D48": (4, 4, 4, 48), "D48r": (4, 4, 4, 48), "W/W": (4, 4, 4, 49), "SWd/SWd": (4, 4, 4, 49),
         "SW/SW": (4, 4, 4, 49), "W": (2, 2, 2, 7), "SWd": (2, 2, 2, 7), "R336": (3, 3, 6, 40),
         "R363": (3, 6, 3, 40), "R633": (6, 3, 3, 40), "R336/W": (6, 6, 12, 280), "R633/W": (12, 6, 6, 280),
         "W/R336": (6, 6, 12, 280), "D48/SWd": (8, 8, 8, 336)}


def plan_shape(name):
    if name in FIXED:
        return FIXED[name]
    m = re.fullmatch(r"PM([0-9]+)x([0-9]+)x([0-9]+)", name)
    if not m:
        return None
    a, b, c = map(int, m.groups())
    path = os.path.join(HERE, "..", "schemes", "pm", f"pm_{a}x{b}x{c}_L.slp")
    return a, b, c, sum(1 for line in open(path) if ":=" in line)


def blk(X, g, al=32):
    return X // g if X % g == 0 else -(-(-(-X // g)) // al) * al


def feats(M, K, N, m, k, n, r):
    bm, bk, bn = blk(M, m), blk(K, k), blk(N, n)
    rho = r * bm * bk * bn / (M * K * N)
    extra = r * (bm * bk + bk * bn + bm * bn) * 2
    return rho, (M * K + N * K + M * N) * 2 + extra, extra


def load(paths):
    out = []
    for path in paths:
        rows = [ln.split() for ln in open(path) if ln[:1].isdigit()]
        c = {r[0]: float(r[4]) for r in rows if r[1] == "C"}
        for r in rows:
            if r[1] != "C" and r[2] == "1" and r[3] == "1" and plan_shape(r[1]):
                M, K, N = map(int, r[0].split("x"))
                out.append((M, K, N, r[1], c[r[0]], float(r[4])))
    return out


def fit(data):
    X = np.array([[feats(M, K, N, *plan_shape(p))[0] * tc, feats(M, K, N, *plan_shape(p))[1] / 1e6]
                  for M, K, N, p, tc, t in data])
    y = np.array([t for *_, t in data])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return a, b, X @ np.array([a, b]), y


def main():
    cmd, paths = sys.argv[1], sys.argv[2:]
    data = load(paths)
    a, b, pred, y = fit(data)
    print(f"# fit on {len(data)} calls: a {a:.3f}, BW {1 / b:.0f} GB/s, rms error {100 * np.sqrt(np.mean((pred / y - 1) ** 2)):.1f}%")
    if cmd in ("fit", "predict"):
        for (M, K, N, p, tc, t), pr in zip(data, pred):
            print(f"{M}x{K}x{N} {p:9s} measured {tc / t:.3f}x predicted {tc / pr:.3f}x ({100 * (pr / t - 1):+.1f}% time)")
        return
    st = json.load(open(STATUS))
    cands = {}
    for f, v in st.items():
        rk = {ring: v["ranks"].get(ring) for ring in ("ZT", "Z", "Q")}
        best = min(x for x in rk.values() if x)
        ring = [x for x in ("ZT", "Z", "Q") if rk[x] == best][0]
        for o in set(itertools.permutations(map(int, f.split("x")))):
            cands[o] = (best, ring)
    tm = {}
    for M, K, N, p, tc, t in data:
        tm[(M, K, N)] = tc
    for (M, K, N), tc in tm.items():
        res = []
        for (m, k, n), (r, ring) in cands.items():
            rho, byts, extra = feats(M, K, N, m, k, n, r)
            res.append((extra / 1e6, tc / (a * rho * tc + b * byts / 1e6), f"<{m}x{k}x{n}:{r}>{ring}"))
        d48 = [x for x in res if x[2].startswith("<4x4x4:48>")][0]
        res.sort()
        front, best = [], 0.0
        for e, sp, name in res:
            if sp > best + 0.003:
                front.append((e, sp, name))
                best = sp
        print(f"{M}x{K}x{N}: MLX {tc:.1f} ms; D48 predicted {d48[1]:.3f}x at {d48[0]:.0f} MB; frontier "
              + " | ".join(f"{nm} {sp:.3f}x {e:.0f} MB" for e, sp, nm in front if e < 2.5 * d48[0]))


if __name__ == "__main__":
    main()
