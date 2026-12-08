#!/usr/bin/env python3
"""Streaming the scheme's factors into the GEMM (a negative result, 2026-12-04).

MLX's steel GEMM (its BlockLoader / BlockMMA headers, shipped in the Python package under
mlx/include) is inlined into mx.fast.metal_kernel: the plain kernel (64 x 64 x 16 tiles, 2 x 2
simdgroups, as MLX uses on the M4 Pro) is bit-identical to A @ W^T at the same speed.  The
streaming kernel forms each left and right factor tile while loading it - the scheme's
coefficients times the A blocks (W blocks) it uses, summed in FP32, rounded to BF16 once, as the
fused left/right passes do - so the factors are never written; one grid layer per product, the
products then go through mlx_fused's product pass.  Result: the GEMM becomes cache-bandwidth bound,
each extra term of a factor costs ~19% of the GEMM's time (each A / W tile is loaded once per tile
of the other operand, times its terms), so streaming loses to writing the factors once:
W (2 + 2 terms) 127 ms against 96 ms, D48 (5.5 + 7.2 terms) 253 ms against 83 ms at
8192x4096x12288.  results/mlx_stream_bf16_2026-12-04.txt.

  mlx_stream.py plain SHAPES                 the plain steel kernel against MLX
  mlx_stream.py stream SHAPES PLANS          streamed factors against the fused passes
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import mlx_fused as mf  # noqa: E402
INC = os.path.join(os.path.dirname(mx.__file__), "include")

def flatten(path, seen=None):
    seen = set() if seen is None else seen
    if path in seen:
        return ""
    seen.add(path)
    out = []
    for line in open(os.path.join(INC, path)):
        m = re.match(r'\s*#include\s+"([^"]+)"', line)
        if m:
            out.append(flatten(m.group(1), seen))
        elif re.match(r"\s*#pragma\s+once", line):
            continue
        else:
            out.append(line)
    return "".join(out)

HEADER = flatten("mlx/backend/metal/kernels/steel/gemm/gemm.h") + "\n"

PLAIN = """
using namespace mlx::steel;
constexpr short BM_ = 64, BN_ = 64, BK_ = 16, WM_ = 2, WN_ = 2;
using G = GEMMKernel<T, T, BM_, BN_, BK_, WM_, WN_, false, true, true, true, float>;
threadgroup T As[G::tgp_mem_size_a];
threadgroup T Bs[G::tgp_mem_size_b];
const ushort lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
const int tx = threadgroup_position_in_grid.x, ty = threadgroup_position_in_grid.y;
const int tid_y = (ty << SW) + (tx & ((1 << SW) - 1));
const int tid_x = tx >> SW;
if (tid_x >= N / BN_ || tid_y >= M / BM_) return;
const device T* Ap = A + size_t(tid_y * BM_) * K;
const device T* Bp = W + size_t(tid_x * BN_) * K;
device T* D = C + size_t(tid_y * BM_) * N + tid_x * BN_;
typename G::loader_a_t la(Ap, K, As, sgi, lane);
typename G::loader_b_t lb(Bp, K, Bs, sgi, lane);
typename G::mma_t mma(sgi, lane);
for (int k = 0; k < K / BK_; k++) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  la.load_unsafe();
  lb.load_unsafe();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mma.mma(As, Bs);
  la.next();
  lb.next();
}
mma.store_result(D, N);
"""

def plain_kernel():
    return mx.fast.metal_kernel(name="steel_plain_nt", input_names=["A", "W"], output_names=["C"],
                                source=PLAIN, header=HEADER, ensure_row_contiguous=True)

def run_plain(k, A, W, sw=2):
    M, K = A.shape; N = W.shape[0]
    tn, tm = N // 64, M // 64
    gx, gy = tn << sw, -(-tm // (1 << sw))
    return k(inputs=[A, W], template=[("T", A.dtype), ("M", M), ("N", N), ("K", K), ("SW", sw)],
             grid=(128 * gx, gy, 1), threadgroup=(128, 1, 1), output_shapes=[(M, N)], output_dtypes=[A.dtype])[0]

def tm(fn, reps=9):
    mx.eval(fn()); ts = []
    for _ in range(reps):
        mx.synchronize(); t0 = time.perf_counter(); mx.eval(fn()); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * 1e3



SRC = """
using namespace mlx::steel;
constexpr short BM_ = 64, BN_ = 64, BK_ = 16, WM_ = 2, WN_ = 2;
using G = GEMMKernel<T, T, BM_, BN_, BK_, WM_, WN_, false, true, true, true, float>;
constexpr short LD = BK_ + 16 / sizeof(T);          // threadgroup row stride (steel's padding)
threadgroup T As[G::tgp_mem_size_a];
threadgroup T Bs[G::tgp_mem_size_b];
const ushort lane = thread_index_in_simdgroup, sgi = simdgroup_index_in_threadgroup;
const int t = threadgroup_position_in_grid.z;
const int tx = threadgroup_position_in_grid.x, ty = threadgroup_position_in_grid.y;
const int tid_y = (ty << SW) + (tx & ((1 << SW) - 1));
const int tid_x = tx >> SW;
if (tid_x >= BN / BN_ || tid_y >= BM / BM_) return;
// each thread loads 8 consecutive elements of one row of the 64 x 16 tile (steel's BlockLoader layout)
const short th = sgi * 32 + lane, bi = th / 2, bj = 8 * (th % 2);
const device T* a0 = A + size_t(tid_y * BM_ + bi) * K + bj;     // row of block (0, 0) of A
const device T* w0 = W + size_t(tid_x * BN_ + bi) * K + bj;     // row of block (0, 0) of W
threadgroup T* da = As + bi * LD + bj;
threadgroup T* db = Bs + bi * LD + bj;
const int ua = UP[t], ub = UP[t + 1], va = VP[t], vb = VP[t + 1];
typename G::mma_t mma(sgi, lane);
for (int k = 0; k < BK / BK_; k++) {
  float fa[8] = {0, 0, 0, 0, 0, 0, 0, 0}, fb[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  // 16-byte reads of 8 bf16 values, widened to float in registers (bf16 = the top half of a float)
  for (int i = ua; i < ub; i++) {
    const uint4 v = *((const device uint4*)(a0 + UO[i] + k * BK_));
    const float c = UC[i];
    for (short j = 0; j < 4; j++) {
      fa[2 * j] += c * as_type<float>(v[j] << 16);
      fa[2 * j + 1] += c * as_type<float>(v[j] & 0xFFFF0000u);
    }
  }
  for (int i = va; i < vb; i++) {
    const uint4 v = *((const device uint4*)(w0 + VO[i] + k * BK_));
    const float c = VC[i];
    for (short j = 0; j < 4; j++) {
      fb[2 * j] += c * as_type<float>(v[j] << 16);
      fb[2 * j + 1] += c * as_type<float>(v[j] & 0xFFFF0000u);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (short j = 0; j < 8; j++) { da[j] = T(fa[j]); db[j] = T(fb[j]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mma.mma(As, Bs);
}
mma.store_result(Q + size_t(t) * BM * BN + size_t(tid_y * BM_) * BN + tid_x * BN_, BN);
"""

class StreamLR:
    def __init__(self, plan):
        self.f = mf.Fused(plan)
        lv = mf.plan_level(plan)
        self.U = mf.coeffs(lv.L, lv.m * lv.k, lv.r)   # r x mk
        self.V = mf.coeffs(lv.R, lv.k * lv.n, lv.r)   # r x kn
        self.k = mx.fast.metal_kernel(name="stream_lr", input_names=["A", "W", "UP", "UO", "UC", "VP", "VO", "VC"],
                                      output_names=["Q"], source=SRC, header=HEADER, ensure_row_contiguous=True)
        self.tabs = {}

    def tables(self, M, K, N):
        f = self.f
        bm, bk, bn = M // f.m, K // f.k, N // f.n
        if (M, K, N) not in self.tabs:
            def tab(Mat, off):
                P, O, C = [0], [], []
                for row in Mat:
                    for x, c in enumerate(row):
                        if c:
                            O.append(off(x)); C.append(c)
                    P.append(len(O))
                return mx.array(P, dtype=mx.int32), mx.array(O, dtype=mx.int32), mx.array(C, dtype=mx.float32)
            ua = tab(self.U, lambda x: (x // f.k) * bm * K + (x % f.k) * bk)          # A block (i, j)
            va = tab(self.V, lambda y: (y % f.n) * bn * K + (y // f.n) * bk)          # B block (p, q) = W rows q, cols p
            self.tabs[(M, K, N)] = ua + va
        return self.tabs[(M, K, N)]

    def products(self, A, W, sw=0):
        M, K = A.shape; N = W.shape[0]; f = self.f
        bm, bk, bn = M // f.m, K // f.k, N // f.n
        assert bm % 64 == 0 and bn % 64 == 0 and bk % 16 == 0
        gx, gy = (bn // 64) << sw, -(-(bm // 64) // (1 << sw))
        return self.k(inputs=[A, W, *self.tables(M, K, N)],
                      template=[("T", A.dtype), ("BM", bm), ("BN", bn), ("BK", bk), ("K", K), ("SW", sw)],
                      grid=(128 * gx, gy, f.r), threadgroup=(128, 1, 1),
                      output_shapes=[(f.r, bm, bn)], output_dtypes=[A.dtype])[0]

    def __call__(self, A, W, sw=0):
        return self.f.post(self.products(A, W, sw), A.shape[0], W.shape[0])

def plain_main(shapes):
    k = plain_kernel()
    for sh in shapes.split(","):
        M, K, N = map(int, sh.split("x"))
        A = mx.random.normal((M, K)).astype(mx.bfloat16); W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
        mx.eval(A, W)
        d = float(mx.max(mx.abs(run_plain(k, A, W, 0).astype(mx.float32) - (A @ W.T).astype(mx.float32))))
        print(f"plain {sh} maxdiff {d:.3g} mlx {tm(lambda: A @ W.T):.2f} steel {tm(lambda: run_plain(k, A, W, 0)):.2f}", flush=True)


def stream_main(shapes, plans):
    for plan in plans.split(","):
        s = StreamLR(plan)
        print(plan, "nnz per factor: left %.2f right %.2f" % (np.count_nonzero(s.U) / s.f.r, np.count_nonzero(s.V) / s.f.r))
        for sh in shapes.split(","):
            M, K, N = map(int, sh.split("x"))
            A = mx.random.normal((M, K)).astype(mx.bfloat16); W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
            mx.eval(A, W)
            ref = A.astype(mx.float32) @ W.astype(mx.float32).T
            rel = lambda y: float(mx.sqrt(mx.sum((y.astype(mx.float32) - ref) ** 2) / mx.sum(ref ** 2)))
            ec = rel(A @ W.T)
            Cs, Cf = s(A, W), s.f.linear(A, W)
            F, G = s.f.left(A), s.f.right_t(W).swapaxes(1, 2); mx.eval(F, G)
            r = {"mlx": tm(lambda: A @ W.T), "fused": tm(lambda: s.f.linear(A, W)),
                 "fused_gemm": tm(lambda: mx.matmul(F, G)), "stream": tm(lambda: s(A, W)),
                 "stream_gemm": tm(lambda: s.products(A, W))}
            print(f"  {sh} err/mlx stream {rel(Cs) / ec:.2f} fused {rel(Cf) / ec:.2f} maxdiff(stream-fused) "
                  f"{float(mx.max(mx.abs(Cs.astype(mx.float32) - Cf.astype(mx.float32)))):.3g} | "
                  + " ".join(f"{a} {b:.2f}" for a, b in r.items()), flush=True)


if __name__ == "__main__":
    print(f"# mlx_stream {' '.join(sys.argv[1:])} mlx {mx.__version__} {time.ctime()}")
    if sys.argv[1] == "plain":
        plain_main(sys.argv[2])
    else:
        stream_main(sys.argv[2], sys.argv[3])
