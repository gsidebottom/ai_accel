#!/usr/bin/env python3
"""Fused-pass scheme plans on Apple's GPU in 16 bits: speed and error against MLX's GEMM.

A plan (levels separated by "/", outermost first) is composed into one level: its grid is the
product of the levels' grids, its rank the product of their ranks, and its three straight-line
programs (L: blocks of A -> left factors, R: blocks of B -> right factors, P: products -> blocks
of C) are the Kronecker compositions of the levels' programs.  Each program becomes one Metal
kernel (mx.fast.metal_kernel): a thread reads one element position of every input block in the
16-bit type, runs the whole program in FP32 registers, and writes that position of every output
block, rounded once.  So a plan costs three passes over memory, whatever its depth: L reads A and
writes the r left factors (r/g^2 times A's size), R the same for B, P reads the r products and
writes C.  The products are one batched MLX GEMM ([r, M/g, K/g] @ [r, K/g, N/g]: 16-bit operands,
FP32 accumulation, 16-bit output), the GEMM DropSW (arXiv:2612.03052) builds on.

Levels (names of doc/matmul_mixed_levels.tex where it has them):
  SW   Strassen's <2x2x2:7> at DPS's accurate point in Q(sqrt3), constants rounded (paper's SW)
  SWd  the same scheme at DPS's dyadic point, coefficients 1, 1/2, 1/4 (the library's SW until
       2026-11-22; no code in the paper)
  W    Winograd's variant (15 additions; DropSW's and SubCuber's scheme)
  S    Strassen's original
  D48  DPS's <4x4x4:48> in its 262-operation accurate form (paper's D48)
  D48r its 315-operation rational form
  B2, B4  the classical 2x2 or 4x4 blocked product as a level, 8 or 64 products (the paper's B2):
       the baseline that separates a scheme's saving from the batched GEMM's own speed

  mlx_fused.py gate                       exact in FP32 against the classical product; BF16 error
                                          ratios against lowperr's (results/lowperr_2026-12-03*)
  mlx_fused.py bench --shapes MxKxN,... --plans C,W,W/W,D48,ops:W/W,... [--dtype bf16|fp16]
                                          [--reps 20] [--rounds 5]
                                          ops:PLAN = the conventional implementation (class Ops), opc:PLAN
                                          the same under mx.compile

bench prints, per shape and plan, the median over rounds of each round's median time of the
whole product and of its parts (L, R, products, P), interleaving the plans round by round after
a dropped warm-up round.
"""
import argparse
import os
import re
import sys
import time

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEVELS = {
    "SW": ("schemes/sw/q3", 2, 7),
    "SWd": ("schemes/opt/dps7", 2, 7),
    "W": ("lowp/winograd", 2, 7),
    "S": ("lowp/strassen", 2, 7),
    "D48": ("../dps48/plinopt/data/4x4x4_48_accurate_262", 4, 48),
    "D48r": ("../dps48/plinopt/data/4x4x4_48_rational", 4, 48),
    "R336": ("schemes/opt/r336", (3, 3, 6), 40),
    "R363": ("schemes/opt/r363", (3, 6, 3), 40),
    "R633": ("schemes/opt/r633", (6, 3, 3), 40),
}
TOK = re.compile(r"\b([a-z][a-z0-9_]*)\b")


def read_prog(path):
    out = []
    for ln in open(path).read().splitlines():
        ln = ln.split("#")[0].strip()
        if not ln:
            continue
        lhs, rhs = ln.rstrip(";").split(":=")
        out.append((lhs.strip(), rhs.strip()))
    return out


class Lv:
    """a level <m x k x n : r>: A is cut into an m x k grid of blocks, B into k x n, C into m x n
    (blocks row-major); programs L (m k blocks of A -> r left factors), R (k n blocks of B -> r right
    factors), P (r products -> m n blocks of C) as [(lhs, rhs)] over i0.. -> o0.."""

    def __init__(self, m, k, n, r, L, R, P, name):
        self.m, self.k, self.n, self.r, self.L, self.R, self.P, self.name = m, k, n, r, L, R, P, name

    @property
    def g(self):
        assert self.m == self.k == self.n, f"{self.name} is rectangular"
        return self.m


def classical(g):
    """B<g>: the classical g x g blocked product as a level, g^3 products (product (i,k,j) = A_ik B_kj)"""
    L = [(f"o{(i * g + k) * g + j}", f"i{i * g + k}") for i in range(g) for k in range(g) for j in range(g)]
    R = [(f"o{(i * g + k) * g + j}", f"i{k * g + j}") for i in range(g) for k in range(g) for j in range(g)]
    P = [(f"o{i * g + j}", "+".join(f"i{(i * g + k) * g + j}" for k in range(g))) for i in range(g) for j in range(g)]
    return Lv(g, g, g, g ** 3, L, R, P, f"B{g}")


def base(name):
    if re.fullmatch(r"B[0-9]+", name):
        return classical(int(name[1:]))
    pm = re.fullmatch(r"PM([0-9]+)x([0-9]+)x([0-9]+)", name)
    if pm:                            # a scheme of Perminov's catalog (pm_levels.py write ...)
        m, k, n = map(int, pm.groups())
        pre = f"schemes/pm/pm_{m}x{k}x{n}"
        r = len(read_prog(os.path.join(ROOT, pre + "_L.slp")))
    else:
        pre, shp, r = LEVELS[name]
        m, k, n = (shp, shp, shp) if isinstance(shp, int) else shp
    rd = lambda s: read_prog(os.path.join(ROOT, f"{pre}_{s}.slp"))
    return Lv(m, k, n, r, rd("L"), rd("R"), rd("P"), name)


def inst(prog, prefix, inmap):
    """a copy of prog with input i<j> read from inmap[j] and every other name prefixed"""
    sub = lambda m: inmap[int(m.group(1)[1:])] if re.fullmatch(r"i[0-9]+", m.group(1)) else prefix + m.group(1)
    return [(prefix + l, TOK.sub(sub, r)) for l, r in prog]


def gidx(I, s, ocols, irows, icols):
    """index (row-major) in the composed grid of sub-block s (of an irows x icols grid) of outer
    block I (of a grid with ocols columns)"""
    R = (I // ocols) * irows + s // icols
    C = (I % ocols) * icols + s % icols
    return R * (ocols * icols) + C


def compose(a, b):
    """level a on the problem, level b on each of a's products, as one level <a.m b.m x a.k b.k x
    a.n b.n : a.r b.r>"""
    ro, ri = a.r, b.r

    def lr(pa, pb, orows, ocols, irows, icols):
        prog = []
        for s in range(irows * icols):    # a's program on sub-position s of its blocks
            prog += inst(pa, f"u{s}_", {I: f"i{gidx(I, s, ocols, irows, icols)}" for I in range(orows * ocols)})
        for K in range(ro):               # b's program on a's factor K
            prog += inst(pb, f"v{K}_", {s: f"u{s}_o{K}" for s in range(irows * icols)})
            prog += [(f"o{K * ri + k}", f"v{K}_o{k}") for k in range(ri)]
        return prog

    P = []
    for K in range(ro):                   # b's product program on a's product K
        P += inst(b.P, f"w{K}_", {k: f"i{K * ri + k}" for k in range(ri)})
    for s in range(b.m * b.n):            # a's product program on sub-position s
        P += inst(a.P, f"z{s}_", {K: f"w{K}_o{s}" for K in range(ro)})
        P += [(f"o{gidx(I, s, a.n, b.m, b.n)}", f"z{s}_o{I}") for I in range(a.m * a.n)]
    return Lv(a.m * b.m, a.k * b.k, a.n * b.n, ro * ri, lr(a.L, b.L, a.m, a.k, b.m, b.k),
              lr(a.R, b.R, a.k, a.n, b.k, b.n), P, a.name + "/" + b.name)


def plan_level(plan):
    lv = None
    for n in plan.split("/"):
        lv = base(n) if lv is None else compose(lv, base(n))
    return lv


NUM = re.compile(r"(?<![a-z_0-9.])([0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?)(?![0-9.])")


def metal_expr(rhs):
    return NUM.sub(lambda m: repr(float(m.group(1))) + "f", rhs)


def metal_source(prog, nin, nout, inp, outp, mode, pr, pc, peel=False):
    """kernel body; thread (x, y) = (column c, row rw) of a block of BR x BC elements; template
    ints XR, XC: the logical rows and columns of the matrix read (modes L, R, Rt) or written (P).
    A matrix whose sides are not multiples of the grid is padded: blocks overhang its last rows
    and columns, which read as zero and are not written.  pr x pc: the program's grid on that
    matrix.  Modes:
      L   the input is A (XR x XC) in a pr x pc grid; the output [nout, BR, BC] (left factors)
      R   the input is B (XR x XC) in a pr x pc grid; the output [nout, BR, BC] (right factors)
      Rt  the input is W = B^T (XR = N rows, XC = K columns), B's grid pr x pc (k x n); the
          output is the transposed right factors [nout, BR = BN, BC = BK]
      P   the input is the products [nin, BR, BC]; the output C (XR x XC) in a pr x pc grid
    peel (mode L): row 0 of A reads as zero."""
    body = ["uint c = thread_position_in_grid.x, rw = thread_position_in_grid.y;",
            "if (c >= BC || rw >= BR) return;"]
    names = []
    for l, _ in prog:
        if l not in names:
            names.append(l)
    for j in range(nin):
        if mode == "P":
            body.append(f"float i{j} = static_cast<float>({inp}[({j}u * BR + rw) * BC + c]);")
            continue
        bi, bj = j // pc, j % pc
        if mode == "Rt":                  # B block (bi, bj) element (c, rw) = W[bj*BR + rw, bi*BC + c]
            row, col = f"({bj}u * BR + rw)", f"({bi}u * BC + c)"
        else:
            row, col = f"({bi}u * BR + rw)", f"({bj}u * BC + c)"
        cond = f"{row} < XR && {col} < XC"
        if peel and mode == "L" and bi == 0:
            cond = f"rw != 0u && {cond}"
        body.append(f"float i{j} = ({cond}) ? static_cast<float>({inp}[{row} * XC + {col}]) : 0.0f;")
    body.append("float " + ", ".join(names) + ";")
    body += [f"{l} = {metal_expr(r)};" for l, r in prog]
    for j in range(nout):
        if mode == "P":
            row, col = f"({j // pc}u * BR + rw)", f"({j % pc}u * BC + c)"
            body.append(f"if ({row} < XR && {col} < XC) {outp}[{row} * XC + {col}] = static_cast<T>(o{j});")
        else:
            body.append(f"{outp}[({j}u * BR + rw) * BC + c] = static_cast<T>(o{j});")
    return "\n".join(body)


def coeffs(prog, nin, nout):
    """the matrix of a linear straight-line program (nout x nin), by running it on unit vectors"""
    M = np.zeros((nout, nin))
    for j in range(nin):
        env = {f"i{x}": float(x == j) for x in range(nin)}
        for l, r in prog:
            env[l] = eval(r, {"__builtins__": {}}, env)
        M[:, j] = [env[f"o{i}"] for i in range(nout)]
    return M


def acc_source(plan):
    """the product pass of a plan of two or more levels, accumulating: for each product K of the
    outer level a, the inner levels' product program (on the ri products K*ri..K*ri+ri-1) gives
    the b.m x b.n sub-blocks of K's product, which are added into the outputs with a's product
    program's coefficients.  Live registers: the outputs plus one inner program, where the
    composed program keeps all ro x (inner blocks) inner results live (D48/SWd: 192, which spill).
    Writes C (XR x XC) as mode P of metal_source does."""
    names = plan.split("/")
    a, b = base(names[0]), plan_level("/".join(names[1:]))
    ro, ri = a.r, b.r
    nI, nS = a.m * a.n, b.m * b.n
    Pa = coeffs(a.P, ro, nI)
    body = ["uint c = thread_position_in_grid.x, rw = thread_position_in_grid.y;",
            "if (c >= BC || rw >= BR) return;",
            "float " + ", ".join(f"y{I}_{s} = 0.0f" for I in range(nI) for s in range(nS)) + ";"]
    inner = [n for n in dict.fromkeys(l for l, _ in b.P)]
    for K in range(ro):
        body.append("{")
        body += [f"float i{k} = static_cast<float>(Q[({K * ri + k}u * BR + rw) * BC + c]);" for k in range(ri)]
        body.append("float " + ", ".join(inner) + ";")
        body += [f"{l} = {metal_expr(r)};" for l, r in b.P]
        for I in range(nI):
            cf = float(Pa[I, K])
            if cf == 0:
                continue
            for s in range(nS):
                if cf == 1:
                    body.append(f"y{I}_{s} += o{s};")
                elif cf == -1:
                    body.append(f"y{I}_{s} -= o{s};")
                else:
                    body.append(f"y{I}_{s} = fma({cf!r}f, o{s}, y{I}_{s});")
        body.append("}")
    for I in range(nI):
        for s in range(nS):
            R, Cc = (I // a.n) * b.m + s // b.n, (I % a.n) * b.n + s % b.n
            row, col = f"({R}u * BR + rw)", f"({Cc}u * BC + c)"
            body.append(f"if ({row} < XR && {col} < XC) C[{row} * XC + {col}] = static_cast<T>(y{I}_{s});")
    return "\n".join(body)


class Fused:
    """pacc: the product pass accumulates (acc_source) instead of running the composed program;
    None = for plans whose composed product program has more than PACC_MIN inputs.  Measured
    2026-12-03 (M4 Pro, MLX 0.32.5): the two are equally fast (D48/SWd's product pass is held to
    ~115 GB/s by its 336 input streams, not by registers: a kernel that only loads and sums them
    takes 90% of its time), but the composed kernel of SWd/D48 was miscompiled at 4096x4096x14336
    (block (0,0) of C wrong; right with the block sizes passed at run time, and at other shapes),
    so the long product programs accumulate.  The bench checks every plan's error at every shape.

    Rectangular levels (R336, R363, R633: DPS's accurate <3x3x6:40> in its three orientations) and
    sides that are not multiples of the grid: a side X cut into g blocks uses X/g when g divides
    X, else blocks of ceil(X/g) rounded up to a multiple of AL; the kernels read zeros beyond the
    matrices' edges and write only inside them."""
    PACC_MIN = 64
    AL = 32

    def __init__(self, plan, pacc=None):
        self.plan = plan
        lv = plan_level(plan)
        self.m, self.k, self.n, self.r = lv.m, lv.k, lv.n, lv.r
        self.g = lv.m if lv.m == lv.k == lv.n else None
        self.pacc = ("/" in plan and lv.r > self.PACC_MIN) if pacc is None else pacc
        self.sync = True
        self._lv = lv
        self._k = {}
        self.tag = re.sub(r"[^A-Za-z0-9]", "_", plan) + ("_acc" if self.pacc else "")

    def kern(self, which):
        """the passes, made on first use: L (left), Lp (left, row 0 peeled), R (right, from B),
        Rt (right, from W = B^T, transposed factors), P (products -> C)"""
        if which not in self._k:
            lv = self._lv
            if which == "P" and self.pacc:
                src, i, o = acc_source(self.plan), "Q", "C"
            else:
                prog, nin, nout, i, o, mode, pr, pc, kw = {
                    "L": (lv.L, lv.m * lv.k, lv.r, "A", "F", "L", lv.m, lv.k, {}),
                    "Lp": (lv.L, lv.m * lv.k, lv.r, "A", "F", "L", lv.m, lv.k, {"peel": True}),
                    "R": (lv.R, lv.k * lv.n, lv.r, "B", "F", "R", lv.k, lv.n, {}),
                    "Rt": (lv.R, lv.k * lv.n, lv.r, "W", "F", "Rt", lv.k, lv.n, {}),
                    "P": (lv.P, lv.r, lv.m * lv.n, "Q", "C", "P", lv.m, lv.n, {})}[which]
                src = metal_source(prog, nin, nout, i, o, mode, pr, pc, **kw)
            self._k[which] = mx.fast.metal_kernel(name=f"{which}_{self.tag}", input_names=[i],
                                                  output_names=[o], source=src)
        return self._k[which]

    def blk(self, X, g):
        return X // g if X % g == 0 else -(-(-(-X // g)) // self.AL) * self.AL

    def _pass(self, which, x, rows, cols, xr, xc, out_shape, dt):
        return self.kern(which)(inputs=[x], template=[("T", dt), ("BR", rows), ("BC", cols), ("XR", xr), ("XC", xc)],
                                grid=(cols, rows, 1), threadgroup=(min(512, cols), 1, 1),
                                output_shapes=[out_shape], output_dtypes=[dt])[0]

    def left(self, A, peel=False):
        M, K = A.shape
        bm, bk = self.blk(M, self.m), self.blk(K, self.k)
        return self._pass("Lp" if peel else "L", A, bm, bk, M, K, (self.r, bm, bk), A.dtype)

    def right(self, B):
        K, N = B.shape
        bk, bn = self.blk(K, self.k), self.blk(N, self.n)
        return self._pass("R", B, bk, bn, K, N, (self.r, bk, bn), B.dtype)

    def right_t(self, W):
        """the right factors of B = W^T, transposed: [r, BN, BK], read from W (N x K) directly"""
        N, K = W.shape
        bk, bn = self.blk(K, self.k), self.blk(N, self.n)
        return self._pass("Rt", W, bn, bk, N, K, (self.r, bn, bk), W.dtype)

    def post(self, Q, M, N):
        return self._pass("P", Q, Q.shape[1], Q.shape[2], M, N, (M, N), Q.dtype)

    def __call__(self, A, B):
        return self.post(mx.matmul(self.left(A), self.right(B)), A.shape[0], B.shape[1])

    def linear(self, A, W, peel=False, F=None, mg=1, ng=1):
        """A W^T (a Linear layer, W = N x K) without forming W^T.  peel: row 0 of A is left out of
        the scheme (DropSW's peeling of the first token) and its row of C computed classically.
        F: the left factors, when a sibling layer with the same input has formed them (ungrouped
        only).  mg, ng: products in groups, to bound peak memory.  The products of one call are
        r/(m n) times the output (D48: 3x), all live at once; with mg x ng groups the scheme runs
        on each (rows, columns) group of C in turn and writes it into a preallocated C (an in-place
        slice update), so only one group's products (and left factors; right factors with ng > 1)
        are live.  Every output is still rounded once."""
        M, N = A.shape[0], W.shape[0]
        if mg == 1 and ng == 1:
            if F is None:
                F = self.left(A, peel)
            C = self.post(mx.matmul(F, self.right_t(W).swapaxes(1, 2)), M, N)
        else:
            am, an = self.m * self.AL, self.n * self.AL
            mcut = [M * i // mg // am * am for i in range(mg)] + [M]
            ncut = [N * j // ng // an * an for j in range(ng)] + [N]
            C = mx.zeros((M, N), dtype=A.dtype)
            for j in range(ng):
                n0, n1 = ncut[j], ncut[j + 1]
                Rt = self.right_t(W[n0:n1]).swapaxes(1, 2)
                for i in range(mg):
                    m0, m1 = mcut[i], mcut[i + 1]
                    blk = self.post(mx.matmul(self.left(A[m0:m1], peel and m0 == 0), Rt), m1 - m0, n1 - n0)
                    if ng == 1:
                        C[m0:m1] = blk
                    else:
                        C[m0:m1, n0:n1] = blk
                    if self.sync:
                        mx.eval(C)    # MLX frees a group's buffers only after its command buffer ends
        if peel:
            C[0:1] = A[0:1] @ W.T
        return C

    def extra_words(self, M, K, N):
        """elements live in one ungrouped call beyond A, W and C: left and right factors and products"""
        bm, bk, bn = self.blk(M, self.m), self.blk(K, self.k), self.blk(N, self.n)
        return self.r * (bm * bk + bk * bn + bm * bn)


class Ops:
    """the conventional implementation, for comparison: level by level, every operation of the
    programs a separate MLX operation in the 16-bit type (one pass over memory and one rounding
    each); compiled=True lets mx.compile fuse the elementwise operations it can"""

    def __init__(self, plan, compiled=False):
        self.levels = [base(n) for n in plan.split("/")]
        self.fn = mx.compile(self.mm) if compiled else self.mm

    def run(self, prog, ins, nout):
        env = {f"i{j}": x for j, x in enumerate(ins)}
        for l, r in prog:
            env[l] = eval(r, {"__builtins__": {}}, env)
        return [env[f"o{j}"] for j in range(nout)]

    def mm(self, A, B, d=0):
        if d == len(self.levels):
            return A @ B
        lv = self.levels[d]
        g = lv.g
        (M, K), N = A.shape, B.shape[1]
        mb, kb, nb = M // g, K // g, N // g
        Ab = [A[i * mb:(i + 1) * mb, j * kb:(j + 1) * kb] for i in range(g) for j in range(g)]
        Bb = [B[i * kb:(i + 1) * kb, j * nb:(j + 1) * nb] for i in range(g) for j in range(g)]
        Pm = [self.mm(l, r, d + 1) for l, r in zip(self.run(lv.L, Ab, lv.r), self.run(lv.R, Bb, lv.r))]
        Cb = self.run(lv.P, Pm, g * g)
        return mx.concatenate([mx.concatenate(Cb[i * g:(i + 1) * g], axis=1) for i in range(g)], axis=0)

    def __call__(self, A, B):
        return self.fn(A, B)


DT = {"bf16": mx.bfloat16, "fp16": mx.float16, "f32": mx.float32}


def gauss(M, K, N, seed, dt):
    k1, k2 = mx.random.split(mx.random.key(seed))
    A = mx.random.normal((M, K), key=k1).astype(dt)
    B = (mx.random.normal((K, N), key=k2) / np.sqrt(K)).astype(dt)
    return A, B


def relerr(C, ref):
    d = C.astype(mx.float32) - ref
    return float(mx.sqrt(mx.sum(d * d)) / mx.sqrt(mx.sum(ref * ref)))


def gate():
    ok = True
    print("# exactness in FP32 (relative Frobenius against the classical FP32 product)")
    for plan in ["B2", "B4", "W", "S", "SW", "SWd", "D48", "D48r", "W/W", "SW/SW", "SWd/SWd", "D48/SWd", "SWd/D48",
                 "R336", "R363", "R633", "R336/W", "W/R633", "R363/SWd"]:
        f = Fused(plan)
        for M, K, N in [(64 * f.m, 48 * f.k, 40 * f.n), (301, 257, 199)]:   # exact grid, and padded
            A, B = gauss(M, K, N, 1, mx.float32)
            e = relerr(f(A, B), A @ B)
            ok &= e < 1e-5
            print(f"{plan:10s} {M}x{K}x{N} {e:.2e}")
    print("# BF16 error / classical BF16 error at 4096^3, inputs exact in BF16 (lowperr fused:"
          " W 4.59, W/W 12.70, SWd 3.23, SWd/SWd 6.09, SW/SW 5.70, D48 4.94, D48/SWd 9.99)")
    A, B = gauss(4096, 4096, 4096, 1, mx.bfloat16)
    Af, Bf = A.astype(mx.float32), B.astype(mx.float32)
    with mx.stream(mx.cpu):
        ref = mx.matmul(Af, Bf)   # f32 on the CPU (Accelerate); its own error is ~1e-7, far below BF16's
    mx.eval(ref)
    ec = relerr(A @ B, ref)
    print(f"C          {ec:.3e}")
    for plan in ["W", "W/W", "SWd", "SWd/SWd", "SW/SW", "D48", "D48/SWd"]:
        print(f"{plan:10s} {relerr(Fused(plan)(A, B), ref) / ec:.2f}")
    print("# GATE", "PASS" if ok else "FAIL")


def timeit(fn, reps):
    mx.eval(fn())
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench(shapes, plans, dt, reps, rounds):
    print("# shape plan kept total_ms L_ms R_ms gemm_ms P_ms classical_ms speedup speedup_Rfree err_ratio")
    print("# err_ratio: relative Frobenius error against the FP32 product of the 16-bit inputs, over the"
          " classical 16-bit GEMM's; above 30 the run stops (a wrong kernel)")
    for sh in shapes:
        M, K, N = map(int, sh.split("x"))
        A, B = gauss(M, K, N, 1, dt)
        mx.eval(A, B)
        fs = {p: (Ops(p[4:], p.startswith("opc:")) if p[:4] in ("ops:", "opc:") else Fused(p)) for p in plans if p != "C"}
        ref = mx.matmul(A.astype(mx.float32), B.astype(mx.float32))
        mx.eval(ref)
        ec = relerr(A @ B, ref)
        er = {"C": 1.0}
        for p, f in fs.items():
            er[p] = relerr(f(A, B), ref) / ec
            if er[p] > 30:
                print(f"# WRONG {sh} {p} error {er[p]:.1f} x the GEMM's", flush=True)
                sys.exit(1)
        del ref
        parts = {}
        for p, f in fs.items():
            if isinstance(f, Ops):
                continue
            F, G = f.left(A), f.right(B)
            Q = mx.matmul(F, G)
            mx.eval(F, G, Q)
            parts[p] = (F, G, Q)
        res = {p: [] for p in plans}
        for rd in range(rounds + 1):      # round 0 warms the GPU's clocks and is dropped
            if rd == 1:
                res = {p: [] for p in plans}
            for p in plans:
                if p == "C":
                    res[p].append((timeit(lambda: A @ B, reps),))
                    continue
                f = fs[p]
                if isinstance(f, Ops):
                    t = timeit(lambda: f(A, B), reps)
                    res[p].append((t, t, t, t, t))
                    continue
                F, G, Q = parts[p]
                res[p].append((timeit(lambda: f(A, B), reps), timeit(lambda: f.left(A), reps),
                               timeit(lambda: f.right(B), reps), timeit(lambda: mx.matmul(F, G), reps),
                               timeit(lambda: f.post(Q), reps)))
        tc = float(np.median([x[0] for x in res["C"]])) if "C" in res else float("nan")
        for p in plans:
            med = np.median(np.array(res[p]), axis=0) * 1e3
            if p == "C":
                print(f"{sh} C 1.000 {med[0]:.3f} - - - - {tc * 1e3:.3f} 1.000 1.000 1.00", flush=True)
                continue
            f = fs[p]
            if isinstance(f, Ops):
                kept = np.prod([lv.r / lv.g ** 3 for lv in f.levels])
                print(f"{sh} {p} {kept:.3f} {med[0]:.3f} - - - - {tc * 1e3:.3f} {tc * 1e3 / med[0]:.3f} - {er[p]:.2f}", flush=True)
                continue
            kept = f.r / (f.m * f.k * f.n)
            print(f"{sh} {p} {kept:.3f} {med[0]:.3f} {med[1]:.3f} {med[2]:.3f} {med[3]:.3f} {med[4]:.3f} "
                  f"{tc * 1e3:.3f} {tc * 1e3 / med[0]:.3f} {tc * 1e3 / (med[0] - med[2]):.3f} {er[p]:.2f}", flush=True)
    print("# MLXFUSED_DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gate", "bench", "src"])
    ap.add_argument("--shapes", default="4096x4096x4096")
    ap.add_argument("--plans", default="C,W,W/W,SWd/SWd,SW/SW,D48,D48/SWd")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "gate":
        gate()
    elif a.cmd == "src":
        lv = plan_level(a.plans)
        print(metal_source(lv.L, lv.m * lv.k, lv.r, "A", "F", "L", lv.m, lv.k))
    else:
        print(f"# mlx_fused bench {a.dtype} mlx {mx.__version__} {time.ctime()}")
        bench(a.shapes.split(","), a.plans.split(","), DT[a.dtype], a.reps, a.rounds)


if __name__ == "__main__":
    main()
