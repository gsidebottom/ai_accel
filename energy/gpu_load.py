"""a steady GPU load for the meter check: BF16 products 4096 x 4096 x 12288 on MLX for SECONDS"""
import sys, time
import mlx.core as mx

secs = float(sys.argv[1])
a = mx.random.normal((4096, 4096)).astype(mx.bfloat16)
b = mx.random.normal((4096, 12288)).astype(mx.bfloat16)
mx.eval(a, b)
t0 = time.perf_counter()
n = 0
while time.perf_counter() - t0 < secs:
    mx.eval(a @ b)
    n += 1
dt = time.perf_counter() - t0
print(f"# gpu_load: {n} products in {dt:.1f} s, {2 * 4096 * 4096 * 12288 * n / dt / 1e12:.2f} TFLOP/s", flush=True)
