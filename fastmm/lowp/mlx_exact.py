#!/usr/bin/env python3
"""Exact integer scheme products for the prefill of a ternary model (BitNet b1.58) on Apple's GPU.

A BitLinear call at prefill is an integer matrix product: A (M x K, the 8-bit activations of M tokens) times
W^T (W is N x K, entries -1, 0, +1).  FP32 holds every integer below 2^24, and |C| <= 128 K < 2^24, so a
dense FP32 GEMM gives C exactly.  A scheme <m x k x n : r> with dyadic coefficients (in Z[1/2]) is exact too
when no number it forms leaves the exact range; then its output is bit for bit the classical product, and a
scheme costs no accuracy at all (in BF16 the same schemes cost 4.9x the cubic error, lowperr 2026-12-03).

The passes here use integer registers (programs of mlx_fused's levels, scaled to integers: a variable v is
kept as V = 2^e v):
  L   reads A (int8 or a float type holding integers), writes the r left factors, each scaled by 2^eL_r
  R   reads W (N x K, int8), writes the r right factors, transposed, scaled by 2^eR_r
  GEMM  r products in floating point (FP32 accumulation): exact when
        (K/k) max|left factor| max|right factor| < 2^24            (the condition `bounds` reports)
  P   reads the r products as integers, forms 2^e C in int32 (wrap-around is harmless: the result fits),
      shifts, writes C
Integer additions are exact in any order, so the compiler's fast-math reordering cannot matter; the one
floating-point step is the GEMM, whose every partial sum is an integer below the bound.

  mlx_exact.py bounds --plans S,W,W/W,D48,... [--ks 2560,6912] [--amax 128]
        per plan: the scales and worst-case magnitudes, the bits a factor needs, and the largest K for which
        the worst case is exact
  mlx_exact.py check --plans ... --files W.i8,... [--rows 2048] [--acts gauss,uniform,worst,adv]
        C bit for bit against an FP64 product (exact below 2^53) on BitNet weights.  adv: each plan's own
        adversary (Plan.adversary: activations and synthetic weights that reach the plan's worst product), the
        case in which a plan beyond its bound must fail; columns worst_case (exact for every input: K within
        K_max and the factors fit their type) and certificate (exact for this A by its rows' absolute sums)
  mlx_exact.py bench --plans ... --files W.i8,... [--rows 2048] [--reps 9] [--rounds 5]
        time of one call per arm, interleaved, with the exactness of every arm
Arms: `C:f32` (dense FP32 GEMM), `C:bf16`, `C:fp16` (dense 16-bit GEMMs, inexact), `bitlinear` (mlx-lm's
kernel on the packed weights), `PLAN:f32` (integer passes, FP32 factors and products), `PLAN:h` (factors in
FP16 where they fit, products in FP32 through the steel GEMM of mlx_stream with an FP32 output).
"""
import argparse
import os
import sys
import time
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import mlx_fused as mf  # noqa: E402


class Sym:
    """a linear combination of names with exact rational coefficients"""

    def __init__(self, d):
        self.d = {k: v for k, v in d.items() if v != 0}

    @staticmethod
    def of(x):
        return x if isinstance(x, Sym) else Sym({1: Fraction(x)})

    def __add__(self, o):
        o = Sym.of(o)
        return Sym({k: self.d.get(k, 0) + o.d.get(k, 0) for k in set(self.d) | set(o.d)})

    __radd__ = __add__

    def __neg__(self):
        return Sym({k: -v for k, v in self.d.items()})

    def __sub__(self, o):
        return self + (-Sym.of(o))

    def __rsub__(self, o):
        return Sym.of(o) + (-self)

    def __mul__(self, o):
        if isinstance(o, Sym):
            assert set(o.d) <= {1} or set(self.d) <= {1}, "not linear"
            if set(self.d) <= {1}:
                self, o = o, self
            o = o.d.get(1, 0)
        o = Fraction(o)
        return Sym({k: v * o for k, v in self.d.items()})

    __rmul__ = __mul__

    def __truediv__(self, o):
        return self * (1 / Fraction(Sym.of(o).d.get(1, 0)))


def fbits(c):
    """binary places of a dyadic rational; None when it is not dyadic"""
    d = c.denominator
    return d.bit_length() - 1 if d & (d - 1) == 0 else None


def intprog(prog, nin, in_exp):
    """the program scaled to integers.  in_exp[j]: input j is given as 2^in_exp[j] times its value.  Returns
    (statements [(lhs, [(multiplier, name)])], exps {name: e}, vec {name: integer coefficient vector of the
    scaled variable over the (scaled) inputs}); None when a coefficient is not dyadic."""
    exps = {f"i{j}": in_exp[j] for j in range(nin)}
    vec = {f"i{j}": np.array([int(x == j) for x in range(nin)], dtype=object) for j in range(nin)}
    out = []
    for lhs, rhs in prog:
        s = eval(rhs, {"__builtins__": {}}, {n: Sym({n: Fraction(1)}) for n in exps})
        assert 1 not in s.d, "constant term"
        if any(fbits(c) is None for c in s.d.values()):
            return None
        e = max((exps[n] + fbits(c) for n, c in s.d.items()), default=0)
        terms = [(int(c * 2 ** (e - exps[n])), n) for n, c in sorted(s.d.items())]
        v = sum((k * vec[n] for k, n in terms), np.zeros(nin, dtype=object))
        g = 0                                  # drop a common power of two, if any
        while e - g > 0 and terms and all(k % (2 ** (g + 1)) == 0 for k, _ in terms):
            g += 1
        if g:
            terms = [(k >> g, n) for k, n in terms]
            v = v // (2 ** g)
            e -= g
        exps[lhs], vec[lhs] = e, v
        out.append((lhs, terms))
    return out, exps, vec


class Exact:
    """a plan's integer programs and worst-case bounds (amax: the largest |activation|; weights are ternary)"""

    def __init__(self, plan, amax=128):
        lv = mf.plan_level(plan)
        self.plan, self.lv, self.amax = plan, lv, amax
        self.m, self.k, self.n, self.r = lv.m, lv.k, lv.n, lv.r
        self.ok = False
        L = intprog(lv.L, lv.m * lv.k, [0] * (lv.m * lv.k))
        R = intprog(lv.R, lv.k * lv.n, [0] * (lv.k * lv.n))
        if L is None or R is None:
            return
        self.L, eL, vL = L
        self.R, eR, vR = R
        self.eL = [eL[f"o{j}"] for j in range(lv.r)]
        self.eR = [eR[f"o{j}"] for j in range(lv.r)]
        absum = lambda v: int(sum(abs(int(x)) for x in v))
        self.FL = [amax * absum(vL[f"o{j}"]) for j in range(lv.r)]      # worst |scaled left factor|
        self.FR = [absum(vR[f"o{j}"]) for j in range(lv.r)]             # worst |scaled right factor|
        self.vL = [[int(x) for x in vL[f"o{j}"]] for j in range(lv.r)]
        self.vR = [[int(x) for x in vR[f"o{j}"]] for j in range(lv.r)]
        self.FLany = amax * max(absum(v) for v in vL.values())           # ... of any variable of the L program
        self.FRany = max(absum(v) for v in vR.values())
        # for the data-dependent certificate: sum over block rows of the largest |coefficient| in that block row
        self.cL = [int(sum(max(abs(int(x)) for x in vL[f"o{j}"][bi * lv.k:(bi + 1) * lv.k]) for bi in range(lv.m)))
                   for j in range(lv.r)]
        P = intprog(lv.P, lv.r, [self.eL[j] + self.eR[j] for j in range(lv.r)])
        if P is None:
            return
        self.P, eP, _ = P
        self.eP = [eP[f"o{j}"] for j in range(lv.m * lv.n)]
        self.ok = True

    def prodmax(self):
        """the worst |product| per unit of K/k"""
        return max(a * b for a, b in zip(self.FL, self.FR))

    def kmax(self):
        """the largest K (a multiple of k) whose worst case keeps every product below 2^24"""
        return (2 ** 24 - 1) // self.prodmax() * self.k

    def certificate(self, s_max):
        """True when a matrix whose rows have absolute sums <= s_max gives exact products at any K"""
        return max(c * fr for c, fr in zip(self.cL, self.FR)) * s_max < 2 ** 24


def cmd_bounds(a):
    print("# bounds plan grid rank dyadic maxL_bits maxR_bits eL_max eR_max eP_max worst_product_per_K/k K_max "
          + " ".join(f"exact_at_K={k}" for k in a.ks) + " certificate_row_sum_max")
    for plan in a.plans:
        x = Exact(plan, a.amax)
        if not x.ok:
            print(f"bounds {plan} {x.m}x{x.k}x{x.n} {x.r} no")
            continue
        cert = (2 ** 24 - 1) // max(c * fr for c, fr in zip(x.cL, x.FR))
        print(f"bounds {plan} {x.m}x{x.k}x{x.n} {x.r} yes {max(x.FL).bit_length()} {max(x.FR).bit_length()} "
              f"{max(x.eL)} {max(x.eR)} {max(x.eP)} {x.prodmax()} {x.kmax()} "
              + " ".join("yes" if k <= x.kmax() else "no" for k in a.ks) + f" {cert}", flush=True)


# ---------------------------------------------------------------------------------------------- the kernels

def prog_lines(stmts, ty):
    names = list(dict.fromkeys(l for l, _ in stmts))
    u = "u" if ty == "uint" else ""
    out = [f"{ty} " + ", ".join(names) + ";"]
    for lhs, terms in stmts:
        e = "0" + u
        for k, n in sorted(terms, key=lambda t: t[0] < 0):
            e += (" - " if k < 0 else " + ") + (n if abs(k) == 1 else f"{abs(k)}{u} * {n}")
        out.append(f"{lhs} = {e};")
    return out


HEAD = ["uint c = thread_position_in_grid.x, rw = thread_position_in_grid.y;", "if (c >= BC || rw >= BR) return;"]


def src_factor(stmts, nin, nout, inp, mode, pc):
    """L: the input A (XR x XC) in a grid with pc columns; Rt: the input W = B^T (XR = N rows, XC = K columns),
    B's grid with pc columns, the factors transposed.  Integer registers; the factors leave as type T."""
    body = list(HEAD)
    for j in range(nin):
        bi, bj = j // pc, j % pc
        row, col = (f"({bj}u * BR + rw)", f"({bi}u * BC + c)") if mode == "Rt" else (f"({bi}u * BR + rw)", f"({bj}u * BC + c)")
        body.append(f"int i{j} = ({row} < XR && {col} < XC) ? int(static_cast<float>({inp}[{row} * XC + {col}])) : 0;")
    body += prog_lines(stmts, "int")
    body += [f"F[({j}u * BR + rw) * BC + c] = static_cast<T>(float(o{j}));" for j in range(nout)]
    return "\n".join(body)


def src_post(stmts, nin, eP, pc):
    """the products [nin, BR, BC] (integers in FP32) -> C (XR x XC, grid with pc columns); unsigned registers
    (sums wrap, the result fits), an exact shift by the outputs' scale, one conversion to T"""
    body = list(HEAD)
    body += [f"uint i{j} = uint(int(Q[({j}u * BR + rw) * BC + c]));" for j in range(nin)]
    body += prog_lines(stmts, "uint")
    for j, e in enumerate(eP):
        row, col = f"({j // pc}u * BR + rw)", f"({j % pc}u * BC + c)"
        body.append(f"if ({row} < XR && {col} < XC) C[{row} * XC + {col}] = static_cast<T>(float(int(o{j}) >> {e}));")
    return "\n".join(body)


GEMM = """
using namespace mlx::steel;
constexpr short BM_ = 64, BN_ = 64, BK_ = 16, WM_ = 2, WN_ = 2;
using GK = GEMMKernel<T, U, BM_, BN_, BK_, WM_, WN_, false, true, true, true, float>;
threadgroup T As[GK::tgp_mem_size_a];
threadgroup T Bs[GK::tgp_mem_size_b];
const ushort lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
const int t = threadgroup_position_in_grid.z;
const int tid_x = threadgroup_position_in_grid.x, tid_y = threadgroup_position_in_grid.y;
if (tid_x >= BN / BN_ || tid_y >= BM / BM_) return;
const device T* Ap = FL + size_t(t) * BM * BK + size_t(tid_y * BM_) * BK;
const device T* Bp = FR + size_t(t) * BN * BK + size_t(tid_x * BN_) * BK;
device U* D = Q + size_t(t) * BM * BN + size_t(tid_y * BM_) * BN + tid_x * BN_;
typename GK::loader_a_t la(Ap, BK, As, sgi, lane);
typename GK::loader_b_t lb(Bp, BK, Bs, sgi, lane);
typename GK::mma_t mma(sgi, lane);
for (int k = 0; k < BK / BK_; k++) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  la.load_unsafe();
  lb.load_unsafe();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mma.mma(As, Bs);
  la.next();
  lb.next();
}
mma.store_result(D, BN);
"""
_gemm = None


def steel(FL, FR, out=None):
    """[r, BM, BK] x [r, BN, BK]^T -> [r, BM, BN]: MLX's steel GEMM (mlx_stream.py) with the operands' type
    T, FP32 accumulation and its own output type (FP32: the exact product of 16-bit integer factors)"""
    global _gemm
    import mlx_stream as ms
    if _gemm is None:
        _gemm = mx.fast.metal_kernel(name="steel_batched", input_names=["FL", "FR"], output_names=["Q"],
                                     source=GEMM, header=ms.HEADER, ensure_row_contiguous=True)
    r, bm, bk = FL.shape
    bn = FR.shape[1]
    assert bm % 64 == 0 and bn % 64 == 0 and bk % 16 == 0 and FR.shape[2] == bk, (FL.shape, FR.shape)
    out = out or mx.float32
    return _gemm(inputs=[FL, FR], template=[("T", FL.dtype), ("U", out), ("BM", bm), ("BN", bn), ("BK", bk)],
                 grid=(128 * (bn // 64), bm // 64, r), threadgroup=(128, 1, 1),
                 output_shapes=[(r, bm, bn)], output_dtypes=[out])[0]


class Plan(Exact):
    """the plan's three integer passes around a GEMM.  ftype: the factors' type (mx.float16 with the steel
    GEMM, mx.float32 with MLX's); a side that the grid does not divide is padded (blocks of a multiple of 64)."""
    AL = 64

    def __init__(self, plan, ftype, amax=128):
        super().__init__(plan, amax)
        assert self.ok, f"{plan}: not dyadic"
        self.ftype = ftype
        self.tag = "".join(ch if ch.isalnum() else "_" for ch in plan)
        self._k = {}

    def kern(self, which):
        if which not in self._k:
            lv = self.lv
            if which == "L":
                src, i, o = src_factor(self.L, lv.m * lv.k, lv.r, "A", "L", lv.k), "A", "F"
            elif which == "Rt":
                src, i, o = src_factor(self.R, lv.k * lv.n, lv.r, "W", "Rt", lv.n), "W", "F"
            else:
                src, i, o = src_post(self.P, lv.r, self.eP, lv.n), "Q", "C"
            self._k[which] = mx.fast.metal_kernel(name=f"x{which}_{self.tag}", input_names=[i], output_names=[o], source=src)
        return self._k[which]

    def blk(self, X, g):
        return X // g if X % (g * self.AL) == 0 else -(-(-(-X // g)) // self.AL) * self.AL

    def _pass(self, which, x, rows, cols, xr, xc, out_shape, dt):
        return self.kern(which)(inputs=[x], template=[("T", dt), ("BR", rows), ("BC", cols), ("XR", xr), ("XC", xc)],
                                grid=(cols, rows, 1), threadgroup=(min(512, cols), 1, 1),
                                output_shapes=[out_shape], output_dtypes=[dt])[0]

    def left(self, A):
        M, K = A.shape
        bm, bk = self.blk(M, self.m), self.blk(K, self.k)
        return self._pass("L", A, bm, bk, M, K, (self.r, bm, bk), self.ftype)

    def right_t(self, W):
        N, K = W.shape
        bk, bn = self.blk(K, self.k), self.blk(N, self.n)
        return self._pass("Rt", W, bn, bk, N, K, (self.r, bn, bk), self.ftype)

    def products(self, FL, FR):
        if self.ftype == mx.float32:
            return mx.matmul(FL, FR.swapaxes(1, 2))
        return steel(FL, FR)

    def post(self, Q, M, N, out):
        return self._pass("P", Q, Q.shape[1], Q.shape[2], M, N, (M, N), out)

    def fits(self, amax=None):
        """the worst-case factors fit the factors' type (FP16 holds every integer up to 2048)"""
        if self.ftype == mx.float32:
            return True
        return max(self.FL) * (amax or self.amax) <= 2048 * self.amax and max(self.FR) <= 2048

    def adversary(self, M, K, N, seed=3):
        """inputs that drive the product with the largest worst case to its bound: every block of A is
        -128 or -127 (at random) times the sign of that product's left coefficient, every block of W the sign
        of its right coefficient (random where the coefficient is 0).  Returns (a8, w8)."""
        r = np.random.default_rng(seed)
        j = int(np.argmax([x * y for x, y in zip(self.FL, self.FR)]))
        bm, bk, bn = self.blk(M, self.m), self.blk(K, self.k), self.blk(N, self.n)
        a = r.integers(-128, 128, (self.m * bm, self.k * bk)).astype(np.int64)
        w = r.integers(-1, 2, (self.n * bn, self.k * bk)).astype(np.int64)
        for p, c in enumerate(self.vL[j]):
            if c:
                bi, bj = p // self.k, p % self.k
                a[bi * bm:(bi + 1) * bm, bj * bk:(bj + 1) * bk] = -np.sign(c) * r.integers(127, 129, (bm, bk))
        for q, c in enumerate(self.vR[j]):
            if c:
                bi, bj = q // self.n, q % self.n          # B block (bi, bj) = W rows of bj, columns of bi
                w[bj * bn:(bj + 1) * bn, bi * bk:(bi + 1) * bk] = np.sign(c)
        return a[:M, :K].clip(-128, 127).astype(np.int8), w[:N, :K].astype(np.int8)

    def linear(self, A, W, out=None):
        """A (M x K, integers in any type) times W^T (W: N x K int8) -> C in type `out` (FP32: exact)"""
        return self.post(self.products(self.left(A), self.right_t(W)), A.shape[0], W.shape[0], out or mx.float32)


# ------------------------------------------------------------------------------------------- data and arms

def acts(kind, M, K, seed, w=None):
    """8-bit activations.  gauss: Gaussian rows with a few large channels, scaled so that each row's largest
    entry is 127 and rounded (BitNet's per-token absmax quantizer); uniform: every value of int8 equally
    likely; worst: row i is -128 sign(w[i mod N]) with -128 where w is 0, so C[i, i mod N] = -128 nnz"""
    r = np.random.default_rng(seed)
    if kind == "gauss":
        x = r.standard_normal((M, K)).astype(np.float32)
        x[:, r.integers(0, K, 8)] *= 6.0
        return np.clip(np.round(x * (127.0 / np.abs(x).max(axis=1, keepdims=True))), -128, 127).astype(np.int8)
    if kind == "uniform":
        return r.integers(-128, 128, (M, K), dtype=np.int8)
    assert kind == "worst"
    s = w[np.arange(M) % w.shape[0]].astype(np.int32)
    return np.where(s == 0, -128, -128 * s).clip(-128, 127).astype(np.int8)


def read_w(fn):
    if fn.startswith("rand:"):                 # rand:NxK: random ternary weights, 40% zeros, signs balanced
        N, K = map(int, fn[5:].split("x"))
        return np.random.default_rng(7).choice(np.array([-1, 0, 0, 1, 0, -1, 1, 0, -1, 1], np.int8), (N, K))
    N, K = map(int, os.path.basename(fn).rsplit("_", 1)[1][:-3].split("x"))
    return np.fromfile(fn, dtype=np.int8).reshape(N, K)


FT = {"f32": "float32", "h": "float16"}


class Arm:
    """C:f32 C:bf16 C:fp16 (MLX's dense GEMM in that type; U:... the same with W unpacked from int8 per call), C:h (steel, FP16 operands, FP32 output), bitlinear
    (mlx-lm's kernel, packed weights, FP32), PLAN:f32, PLAN:h; a suffix >bf16 rounds C to BF16 in the last pass"""

    def __init__(self, name, a8, w8):
        self.name = name
        body, _, out = name.partition(">")
        self.out = {"": mx.float32, "bf16": mx.bfloat16, "f32": mx.float32}[out]
        plan, _, ty = body.partition(":")
        self.plan, self.ty = plan, ty
        if plan == "bitlinear":
            from mlx_lm.models.bitlinear_layers import BitLinear
            N, K = w8.shape
            pk = np.zeros((N // 4, K), np.uint8)
            for i in range(4):
                pk |= (w8[i * N // 4:(i + 1) * N // 4] + 1).astype(np.uint8) << (2 * i)
            self.bl = BitLinear(K, N, bias=False)
            self.bl.weight, self.bl.weight_scale = mx.array(pk), mx.array([1.0])
            self.A = mx.array(a8).astype(mx.float32)
            self.fn = lambda: self.bl(self.A)
        elif plan == "C" and ty == "h":
            self.A, self.W = mx.array(a8).astype(mx.float16)[None], mx.array(w8).astype(mx.float16)[None]
            self.fn = lambda: steel(self.A, self.W, self.out)[0]
        elif plan == "U":                       # the dense GEMM on weights unpacked from int8 in every call
            dt = {"f32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}[ty]
            self.A, self.W = mx.array(a8).astype(dt), mx.array(w8)
            self.out = dt
            self.fn = lambda: mx.matmul(self.A, self.W.astype(dt).T)
        elif plan == "C":
            dt = {"f32": mx.float32, "bf16": mx.bfloat16, "fp16": mx.float16}[ty]
            self.A, self.W = mx.array(a8).astype(dt), mx.array(w8).astype(dt)
            self.out = dt
            self.fn = lambda: mx.matmul(self.A, self.W.T)
        else:
            self.p = Plan(plan, getattr(mx, FT[ty]))
            self.A, self.W = mx.array(a8).astype(self.p.ftype), mx.array(w8)
            self.fn = lambda: self.p.linear(self.A, self.W, self.out)
        mx.eval(self.A, getattr(self, "W", self.A))

    def parts(self):
        """times of the passes of a scheme arm (ms): L, R, GEMM, P"""
        p = self.p
        FL, FR = p.left(self.A), p.right_t(self.W)
        Q = p.products(FL, FR)
        mx.eval(FL, FR, Q)
        M, N = self.A.shape[0], self.W.shape[0]
        return [tm(f, 5) * 1e3 for f in (lambda: p.left(self.A), lambda: p.right_t(self.W),
                                        lambda: p.products(FL, FR), lambda: p.post(Q, M, N, self.out))]


def tm(fn, reps):
    ts = []
    for _ in range(reps):
        mx.synchronize()
        t0 = time.perf_counter()
        y = fn()
        mx.eval(y)
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
        del y
    return float(np.median(ts))


def verdict(y, ref, out):
    """exact (FP32 output equal to the integer product) or rounded (BF16 output equal to the product rounded
    to BF16), else the largest difference"""
    y = np.array(y.astype(mx.float32)).astype(np.float64)
    if out in (mx.bfloat16, mx.float16):
        want = np.array(mx.array(ref.astype(np.float32)).astype(out).astype(mx.float32)).astype(np.float64)
        return "rounded" if np.array_equal(y, want) else f"maxdiff_{np.abs(y - want).max():.6g}"
    return "exact" if np.array_equal(y, ref) else f"maxdiff_{np.abs(y - ref).max():.6g}"


def cmd_check(a):
    print("# check file MxKxN acts row_sum_max arm worst_case certificate verdict")
    for fn in a.files:
        w8 = read_w(fn)
        N, K = w8.shape
        for kind in a.acts:
            a8 = acts("worst" if kind == "adv" else kind, a.rows, K, 1, w8)
            ref = a8.astype(np.float64) @ w8.astype(np.float64).T
            smax = int(np.abs(a8.astype(np.int64)).sum(axis=1).max())
            for name in a.plans:
                arm = Arm(name, a8, w8)
                wc = ce = "-"
                if hasattr(arm, "p"):
                    if kind == "adv":             # this plan's own adversary; the weights are replaced too
                        aa, ww = arm.p.adversary(a.rows, K, N)
                        arm = Arm(name, aa, ww)
                        ref = aa.astype(np.float64) @ ww.astype(np.float64).T
                        smax = int(np.abs(aa.astype(np.int64)).sum(axis=1).max())
                    wc = "yes" if K <= arm.p.kmax() and arm.p.fits() else "no"
                    amx = int(np.abs(np.array(arm.A.astype(mx.float32))).max())
                    ce = "yes" if arm.p.certificate(smax) and arm.p.fits(amx) else "no"
                print(f"check {os.path.basename(fn)} {a.rows}x{K}x{N} {kind} {smax} {name} {wc} {ce} "
                      f"{verdict(arm.fn(), ref, arm.out)}", flush=True)
                del arm
                mx.clear_cache()


def cmd_bench(a):
    print("# bench file MxKxN arm ms TFLOP/s_of_the_classical_count over_first_arm verdict [L R GEMM P ms]")
    for fn in a.files:
        w8 = read_w(fn)
        N, K = w8.shape
        a8 = acts("gauss", a.rows, K, 1)
        ref = a8.astype(np.float64) @ w8.astype(np.float64).T
        arms = [Arm(n, a8, w8) for n in a.plans]
        ver = [verdict(x.fn(), ref, x.out) for x in arms]
        ts = [[] for _ in arms]
        for rd in range(a.rounds + 1):
            for i, x in enumerate(arms):
                t = tm(x.fn, 3 if x.plan == "bitlinear" else a.reps)
                if rd:
                    ts[i].append(t)
        med = [float(np.median(t)) for t in ts]
        for x, t, v in zip(arms, med, ver):
            extra = " " + " ".join(f"{p:.2f}" for p in x.parts()) if hasattr(x, "p") else ""
            print(f"bench {os.path.basename(fn)} {a.rows}x{K}x{N} {x.name} {t * 1e3:.2f} "
                  f"{2 * a.rows * K * N / t / 1e12:.2f} {med[0] / t:.3f} {v}{extra}", flush=True)
        del arms
        mx.clear_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["bounds", "check", "bench"])
    ap.add_argument("--plans", type=lambda s: s.split(","), default=["S", "W", "W/W", "D48"])
    ap.add_argument("--ks", type=lambda s: [int(v) for v in s.split(",")], default=[2560, 6912])
    ap.add_argument("--amax", type=int, default=128)
    ap.add_argument("--files", type=lambda s: s.split(","), default=[])
    ap.add_argument("--rows", type=int, default=2048)
    ap.add_argument("--acts", type=lambda s: s.split(","), default=["gauss", "uniform", "worst", "adv"])
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    if a.cmd != "bounds":
        global mx
        import mlx.core as mx
        print(f"# mlx_exact {' '.join(sys.argv[1:])} mlx {mx.__version__} {time.ctime()}", flush=True)
    {"bounds": cmd_bounds, "check": cmd_check, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
