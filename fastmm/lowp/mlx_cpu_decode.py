"""(lowp/mlx_cpu_decode.py) (d) on 4-bit weights and on decode.
prefill: one Linear call x W^T with W quantized (mx.quantized_matmul, 4 bits, groups of 64), rows of x split
between MLX's CPU stream and the GPU.
decode: one row; the output columns (rows of W) split instead, in a chain like a model's MLP layers
(4096 -> 12288 -> 4096, repeated), so every call waits for the one before, as in decoding.
  q_split.py prefill M K N fracs [q|bf16]
  q_split.py decode layers fracs [q|bf16]"""
import sys, time
import mlx.core as mx, numpy as np

GS, BITS = 64, 4


def weight(N, K, kind):
    W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
    if kind == "bf16":
        mx.eval(W)
        return ("bf16", W)
    wq, s, b = mx.quantize(W, group_size=GS, bits=BITS)
    mx.eval(wq, s, b)
    return ("q", wq, s, b)


def mm(x, w, stream=None):
    if w[0] == "bf16":
        return mx.matmul(x, mx.transpose(w[1], stream=stream), stream=stream)
    return mx.quantized_matmul(x, w[1], w[2], w[3], transpose=True, group_size=GS, bits=BITS, stream=stream)


def rows_of(w, a, b, stream):
    return (w[0],) + tuple(t[a:b] for t in w[1:])


def tm(fn, reps):
    ts = []
    for _ in range(reps + 1):
        mx.synchronize()
        t0 = time.perf_counter(); y = fn(); mx.eval(y); mx.synchronize(); ts.append(time.perf_counter() - t0)
        del y
    return float(np.median(ts[1:]))


def prefill(M, K, N, fracs, kind):
    x = mx.random.normal((M, K)).astype(mx.bfloat16); mx.eval(x)
    w = weight(N, K, kind)
    ref = x.astype(mx.float32) @ (w[1] if kind == "bf16" else mx.dequantize(w[1], w[2], w[3], group_size=GS, bits=BITS)).astype(mx.float32).T
    mx.eval(ref)
    e0 = None
    for f in fracs:
        mc = int(round(M * f / 32)) * 32
        def run():
            if mc == 0:
                return mm(x, w)
            if mc == M:
                return mm(x, w, mx.cpu)
            with mx.stream(mx.cpu):
                yc = mm(x[:mc], w)
            return mx.concatenate([yc, mm(x[mc:], w)], axis=0)
        t = tm(run, 5)
        y = run()
        e = float(mx.sqrt(mx.sum((y.astype(mx.float32) - ref) ** 2) / mx.sum(ref ** 2)))
        e0 = e0 or e
        print(f"prefill {kind} {M}x{K}x{N} cpu_rows {mc} {t*1e3:.2f} ms {2*M*K*N/t/1e12:.2f} TFLOP/s err {e:.3e} ({e/e0:.2f}x)", flush=True)


def decode(layers, fracs, kind):
    up = [weight(12288, 4096, kind) for _ in range(layers)]
    dn = [weight(4096, 12288, kind) for _ in range(layers)]
    x0 = mx.random.normal((1, 4096)).astype(mx.bfloat16); mx.eval(x0)
    wbytes = sum(t.nbytes for w in up + dn for t in w[1:])
    for f in fracs:
        def lin(x, w):
            N = w[1].shape[0]
            nc = int(round(N * f / 64)) * 64
            if nc == 0:
                return mm(x, w)
            with mx.stream(mx.cpu):
                yc = mm(x, rows_of(w, 0, nc, mx.cpu))
            return mx.concatenate([yc, mm(x, rows_of(w, nc, N, None))], axis=1)
        def run():
            x = x0
            for u, d in zip(up, dn):
                x = lin(mx.maximum(lin(x, u), 0) * 1e-2, d)
            return x
        t = tm(run, 9)
        print(f"decode {kind} {layers} layers (up+down) cpu_cols {f:.3f} {t*1e3:.2f} ms {wbytes/t/1e9:.0f} GB/s of weights "
              f"{t/(2*layers)*1e6:.0f} us/call", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prefill":
        M, K, N = map(int, sys.argv[2].split("x"))
        prefill(M, K, N, [float(v) for v in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "q")
    else:
        decode(int(sys.argv[2]), [float(v) for v in sys.argv[3].split(",")], sys.argv[4] if len(sys.argv) > 4 else "q")
