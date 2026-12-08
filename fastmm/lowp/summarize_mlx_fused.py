#!/usr/bin/env python3
"""Table from a run_mlx_fused.sh log: per shape, each plan's speed as a multiple of MLX's GEMM
(whole product; and with the right pass left out, for weights whose factors are formed once), the
pass times, and the BF16 error ratio from the gate (4096^3).

  summarize_mlx_fused.py results/mlx_fused_DTYPE_DATE.txt
"""
import sys

err, rows, shapes = {}, {}, []
gate = False
for ln in open(sys.argv[1]):
    if ln.startswith("# BF16 error"):
        gate = True
        continue
    f = ln.split()
    if gate and len(f) == 2 and not ln.startswith("#"):
        err[f[0]] = f[1]
        continue
    if ln.startswith("#") or len(f) not in (11, 12) or "x" not in f[0]:
        continue
    gate = False
    if f[0] not in shapes:
        shapes.append(f[0])
    rows[(f[0], f[1])] = f
plans = []
for (s, p) in rows:
    if p not in plans:
        plans.append(p)
print("Speed as a multiple of MLX's BF16 GEMM (median of 5 interleaved rounds of 20 runs); in brackets,"
      " with the right pass left out (weights' factors formed once). ops: = level by level, one MLX"
      " operation per program line; opc: = the same under mx.compile.\n")
print("| plan | kept | error / GEMM's (4096^3; the same at every shape) | " + " | ".join(shapes) + " |")
print("|---|---|---|" + "---|" * len(shapes))
for p in plans:
    cells = []
    for s in shapes:
        f = rows.get((s, p))
        if not f:
            cells.append("")
        elif p == "C":
            cells.append(f"1 ({float(f[3]):.1f} ms)")
        else:
            cells.append(f"{float(f[9]):.3f}" + (f" [{float(f[10]):.3f}]" if f[10] != "-" else ""))
    f4 = rows.get(("4096x4096x4096", p))
    e = f4[11] if f4 and len(f4) == 12 and p != "C" else ("" if p.startswith("op") or p == "C" else err.get(p, ""))
    print(f"| {p} | {rows[(shapes[0], p)][2]} | {e} | " + " | ".join(cells) + " |")
print("\nPass times (ms: L, R, P) and the products' time against the classical GEMM's\n")
print("| shape | plan | L | R | products | P | products / (kept x GEMM) |")
print("|---|---|---|---|---|---|---|")
for s in shapes:
    tc = float(rows[(s, "C")][3])
    for p in plans:
        f = rows.get((s, p))
        if not f or p == "C" or f[4] == "-":
            continue
        print(f"| {s} | {p} | {f[4]} | {f[5]} | {f[6]} | {f[7]} | {float(f[6]) / (float(f[2]) * tc):.3f} |")
