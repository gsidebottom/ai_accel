#!/usr/bin/env python3
"""Levels from Perminov's catalog of fast matrix multiplication schemes (github.com/dronperminov/
FastMatrixMultiplication, cached in perminov_cache/repo; ternary {-1, 0, 1} schemes in
schemes/results/ZT) as straight-line programs for mlx_fused (schemes/pm/pm_MxKxN_{L,R,P}.slp).

A scheme <m x k x n : r> is stored as rows u (r x mk, A row-major), v (r x kn, B row-major) and
w (r x nm, C^T row-major: the trilinear form trace(A B C^T)); every orientation comes from the
symmetries of that form: the cyclic shift (u, v, w) -> (v, w, u) gives <k x n x m>, and the
transpose (A B)^T = B^T A^T gives <n x k x m>.  Each orientation written is checked exactly: the
programs multiply random integer matrices to the classical product.

  pm_levels.py write 2x4x4 4x4x8 ...      every orientation of the catalog's ZT scheme of each format
"""
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CAT = os.path.join(HERE, "..", "..", "perminov_cache", "repo", "schemes", "results", "ZT")
OUT = os.path.join(HERE, "..", "schemes", "pm")


def load(fmt):
    m, k, n = map(int, fmt.split("x"))
    cands = sorted(f for f in os.listdir(CAT) if f.startswith(f"{fmt}_m") and f.endswith("_ZT.json"))
    best = min(cands, key=lambda f: int(f.split("_m")[1].split("_")[0]))
    d = json.load(open(os.path.join(CAT, best)))
    assert d["n"] == [m, k, n]
    U, V, W = (np.array(d[x], dtype=np.int64) for x in ("u", "v", "w"))
    return (m, k, n, U, V, W), best


def cyc(s):
    m, k, n, U, V, W = s
    return (k, n, m, V, W, U)


def tr(s):
    """<m,k,n> -> <n,k,m>: A' = B^T (n x k), B' = A^T (k x m), C'^T = C (m x n)"""
    m, k, n, U, V, W = s
    r = U.shape[0]
    U2 = V.reshape(r, k, n).transpose(0, 2, 1).reshape(r, n * k)
    V2 = U.reshape(r, m, k).transpose(0, 2, 1).reshape(r, k * m)
    W2 = W.reshape(r, n, m).transpose(0, 2, 1).reshape(r, m * n)
    return (n, k, m, U2, V2, W2)


def orientations(s):
    out = {}
    for t in (s, tr(s)):
        for _ in range(3):
            out.setdefault(t[:3], t)
            t = cyc(t)
    return out


def check(s, trials=3):
    m, k, n, U, V, W = s
    rng = np.random.default_rng(1)
    for _ in range(trials):
        A = rng.integers(-9, 10, (m, k))
        B = rng.integers(-9, 10, (k, n))
        prod = (U @ A.reshape(-1)) * (V @ B.reshape(-1))
        Ct = W.T @ prod                    # C^T row-major (n x m)
        if not np.array_equal(Ct.reshape(n, m).T, A @ B):
            return False
    return True


def term(c, x):
    return ("+" if c > 0 else "-") + (f"{abs(c)}*" if abs(c) != 1 else "") + x


def slp(rows, head):
    lines = [head]
    for t, row in enumerate(rows):
        s = "".join(term(int(c), f"i{x}") for x, c in enumerate(row) if c)
        lines.append(f"o{t}:={s.lstrip('+') if s else '0'};")
    return "\n".join(lines) + "\n"


def write(s, src):
    m, k, n, U, V, W = s
    r = U.shape[0]
    assert check(s), f"{m}x{k}x{n} fails"
    os.makedirs(OUT, exist_ok=True)
    head = f"# {{}}: Perminov's catalog {src}, orientation <{m}x{k}x{n}:{r}>, blocks row-major; pm_levels.py"
    pre = os.path.join(OUT, f"pm_{m}x{k}x{n}")
    open(pre + "_L.slp", "w").write(slp(U, head.format("L: blocks of A -> left factors")))
    open(pre + "_R.slp", "w").write(slp(V, head.format("R: blocks of B -> right factors")))
    P = np.zeros((m * n, r), dtype=np.int64)  # C block (i, j) = sum_t W[t][j*m+i] product t
    for i, j in itertools.product(range(m), range(n)):
        P[i * n + j] = W[:, j * m + i]
    open(pre + "_P.slp", "w").write(slp(P, head.format("P: products -> blocks of C")))
    print(f"pm_{m}x{k}x{n} r={r} nnz L {np.count_nonzero(U)} R {np.count_nonzero(V)} P {np.count_nonzero(W)} from {src}")


if __name__ == "__main__":
    assert sys.argv[1] == "write"
    for fmt in sys.argv[2:]:
        s, src = load(fmt)
        assert check(s), f"catalog scheme {fmt} fails the check"
        for o in orientations(s).values():
            write(o, src)
