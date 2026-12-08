#!/usr/bin/env python3
"""One Linear call A W^T (A: M x K, W: N x K, BF16, Gaussian) on the GPU: MLX's product against
mlx_fused plans, with row 0 peeled and products in groups (Fused.linear mg x ng): median time,
peak memory above what was live before the call (allocator cache emptied), and the relative
Frobenius error against the FP32 product.  Round 0 warms up and is not printed.

  mlx_onecall.py SHAPES PLANS GROUPS [REPS]
      e.g. mlx_onecall.py 8192x4096x12288,4096x4096x4096 D48,R336,PM4x2x4 1x1,4x1 7
Columns: shape plan mg ng ms peak_extra_MB out_MB relerr (the plan "C" is MLX's own product;
peak_extra_MB includes the output, out_MB).  Results: results/mlx_onecall_*."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import mlx_fused as mf  # noqa: E402


def run(fn, reps):
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    y = fn()
    mx.eval(y)
    pk = mx.get_peak_memory() - base
    del y
    ts = []
    for _ in range(reps):          # timing with the allocator's cache warm, as inside a model
        mx.synchronize()
        t0 = time.perf_counter()
        y = fn()
        mx.eval(y)
        ts.append(time.perf_counter() - t0)
        del y
    return float(np.median(ts)), pk


def main():
    shapes = [tuple(map(int, s.split("x"))) for s in sys.argv[1].split(",")]
    plans = sys.argv[2].split(",")
    groups = [tuple(map(int, s.split("x"))) for s in sys.argv[3].split(",")]
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    print("# shape plan mg ng ms peak_extra_MB out_MB relerr")
    for M, K, N in shapes:
        A = mx.random.normal((M, K)).astype(mx.bfloat16)
        W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
        mx.eval(A, W)
        out = M * N * 2 / 1e6
        ref = A.astype(mx.float32) @ W.astype(mx.float32).T
        mx.eval(ref)
        rel = lambda y: float(mx.sqrt(mx.sum((y.astype(mx.float32) - ref) ** 2) / mx.sum(ref ** 2)))
        for rd in range(2):
            t, pk = run(lambda: A @ W.T, reps)
            if rd:
                print(f"{M}x{K}x{N} C 1 1 {t * 1e3:.2f} {pk / 1e6:.0f} {out:.0f} {rel(A @ W.T):.2e}", flush=True)
            for p in plans:
                f = mf.Fused(p)
                for mg, ng in groups:
                    t, pk = run(lambda: f.linear(A, W, True, None, mg, ng), reps)
                    if rd:
                        e = rel(f.linear(A, W, True, None, mg, ng))
                        print(f"{M}x{K}x{N} {p} {mg} {ng} {t * 1e3:.2f} {pk / 1e6:.0f} {out:.0f} {e:.2e}", flush=True)


if __name__ == "__main__":
    main()
