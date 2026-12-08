"""(lowp/mlx_cpu_q4.py) 4-bit prefill split: the GPU unpacks W to BF16 (mx.dequantize), the CPU multiplies its rows by it (BF16),
the GPU multiplies the other rows with its 4-bit kernel (mx.quantized_matmul)"""
import sys, time
import mlx.core as mx, numpy as np
GS, BITS = 64, 4
M, K, N = map(int, sys.argv[1].split("x"))
fracs = [float(v) for v in sys.argv[2].split(",")]
x = mx.random.normal((M, K)).astype(mx.bfloat16)
W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
wq, s, b = mx.quantize(W, group_size=GS, bits=BITS); mx.eval(x, wq, s, b); del W
ref = x.astype(mx.float32) @ mx.dequantize(wq, s, b, group_size=GS, bits=BITS).astype(mx.float32).T; mx.eval(ref)
qmm = lambda a: mx.quantized_matmul(a, wq, s, b, transpose=True, group_size=GS, bits=BITS)
def tm(fn, reps=9):
    ts = []
    for _ in range(reps + 1):
        mx.synchronize(); t0 = time.perf_counter(); y = fn(); mx.eval(y); mx.synchronize(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts[1:]))
def peak(fn):
    mx.synchronize(); mx.clear_cache(); mx.reset_peak_memory(); b0 = mx.get_active_memory()
    y = fn(); mx.eval(y); return y, (mx.get_peak_memory() - b0) / 1e6
def err(y): return float(mx.sqrt(mx.sum((y.astype(mx.float32) - ref) ** 2) / mx.sum(ref ** 2)))
t0 = tm(lambda: qmm(x)); y, p0 = peak(lambda: qmm(x)); e0 = err(y)
print(f"{M}x{K}x{N} gpu 4-bit alone {t0*1e3:.2f} ms peak {p0:.0f} MB err {e0:.3e}", flush=True)
for f in fracs:
    mc = int(round(M * f / 32)) * 32
    for mode in ("eval", "async"):
        def run():
            Wd = mx.dequantize(wq, s, b, group_size=GS, bits=BITS)      # on the GPU
            if mode == "async":
                mx.async_eval(Wd)
            else:
                mx.eval(Wd)
            with mx.stream(mx.cpu):
                yc = x[:mc] @ Wd.T
            return mx.concatenate([yc, qmm(x[mc:])], axis=0)
        t = tm(run); y, p = peak(run)
        print(f"{M}x{K}x{N} cpu_rows {mc} {mode:5s} {t*1e3:.2f} ms speedup {t0/t:.3f} peak {p:.0f} MB (+{p-p0:.0f}) err {err(y)/e0:.2f}x", flush=True)
