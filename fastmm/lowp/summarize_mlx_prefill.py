#!/usr/bin/env python3
"""Markdown tables from mlx_prefill.py's ttft log: median time to first token per prompt length
and arm over the kept rounds (round 0 dropped), speedup over the unmodified model, peak memory,
first-token agreement; and the tune step's per-shape speedups and dispatch."""
import sys
from collections import defaultdict

import numpy as np

t = defaultdict(list)
mem = defaultdict(list)
tokd = defaultdict(set)
calls = {}
tune = []
tunegrp = []
tuneerr = []
for ln in open(sys.argv[1]):
    f = ln.split()
    if not f:
        continue
    if f[0] == "tune":
        tune.append((f[1:] + ["", "", "", "0"])[:12] if len(f) < 13 else f[1:13])
    elif f[0] == "tuneerr":
        tuneerr.append(f[1:6] + ([f[6]] if len(f) > 6 else ["0"]))
    elif f[0] == "tunegrp":
        tunegrp.append(f[1:10] + ([f[10]] if len(f) > 10 else ["0"]))
    elif f[0] == "ttft" and f[3] != "0":
        S, arm = int(f[1]), f[2]
        t[S, arm].append(float(f[4]))
        mem[S, arm].append(float(f[5]))
        tokd[S].add(f[6])
        calls[S, arm] = (f[7], f[8])
lens = sorted({S for S, _ in t})
arms = list(dict.fromkeys(a for _, a in t))
print("Time to first token, median of the kept rounds (ms); speedup over the unmodified model (C) in brackets;"
      " peak memory (GB) after the slash\n")
print("| arm | " + " | ".join(f"S = {S}" for S in lens) + " |")
print("|---|" + "---|" * len(lens))
for a in arms:
    row = []
    for S in lens:
        if (S, a) not in t:
            row.append("")
            continue
        m = float(np.median(t[S, a]))
        c = float(np.median(t[S, "C"]))
        row.append(f"{m:.0f} [{c / m:.3f}] / {np.max(mem[S, a]):.1f}")
    print(f"| {a} | " + " | ".join(row) + " |")
print("\nSpread (max/min over kept rounds): " + ", ".join(
    f"{a}@{S} {max(t[S, a]) / min(t[S, a]):.3f}" for S in lens for a in arms if (S, a) in t and a in ("C", "D48+peel")))
print("First tokens identical across arms: " + ", ".join(f"S={S}: {'yes' if len(tokd[S]) == 1 else 'NO ' + str(sorted(tokd[S]))}" for S in lens))
print("Linear calls per prefill (fused, native): " + ", ".join(f"{a}@{S} {calls[S, a][0]}/{calls[S, a][1]}"
                                                           for S in lens for a in arms if a != "C" and (S, a) in calls))
# DropSW (arXiv:2612.03052) Table 6: dense Llama-3.1-8B-Instruct TTFT on the M4 Pro, native and DropSW ms.
# Exact times exist for S = 2048, 4096, 8192 only (16K and 32K appear only in their Figure 2).
DROPSW = {"BF16": {2048: (4049, 3828, "k=1"), 4096: (8393, 7837, "k=1"), 8192: (18059, 16778, "k=1")},
          "FP16": {2048: (4048, 3821, "k=1"), 4096: (8386, 7617, "k=2"), 8192: (18035, 16160, "k=2")}}
dl = [S for S in lens if S in DROPSW["BF16"] and (S, "C") in t]
if dl:
    print("\nAgainst DropSW (Table 6, dense Llama-3.1-8B on the same M4 Pro, mlx-lm, same chunking):"
          " our speedup over C divided by DropSW's speedup over native MLX; >1 = we gain more\n")
    print("DropSW's own speedups: " + "; ".join(
        f"{p} " + ", ".join(f"S={S} {DROPSW[p][S][0] / DROPSW[p][S][1]:.3f} ({DROPSW[p][S][2]})" for S in dl)
        for p in DROPSW) + "\n")
    print("| arm | " + " | ".join(f"S = {S} vs BF16" for S in dl) + " | "
          + " | ".join(f"S = {S} vs FP16" for S in dl) + " |")
    print("|---|" + "---|" * (2 * len(dl)))
    for a in arms:
        if a == "C":
            continue
        ours = {S: float(np.median(t[S, "C"])) / float(np.median(t[S, a])) for S in dl if (S, a) in t}
        cells = [f"{ours[S] / (DROPSW[p][S][0] / DROPSW[p][S][1]):.3f}" if S in ours else ""
                 for p in DROPSW for S in dl]
        print(f"| {a} | " + " | ".join(cells) + " |")
# DropSW Table 6 peak allocator RAM (GB as printed; native, DropSW) for the same rows
DROPSW_MEM = {"BF16": {2048: (15.7, 16.0), 4096: (16.3, 16.5), 8192: (16.9, 17.7)},
              "FP16": {2048: (15.7, 16.0), 4096: (16.3, 16.8), 8192: (16.9, 18.0)}}
if lens and all((S, "C") in mem for S in lens):
    print("\nPeak memory during prefill: GB (mx.get_peak_memory, max over kept rounds), extra over the"
          " unmodified model, and extra as a share of it. DropSW's rows are its Table 6 (Llama-3.1-8B;"
          " different weights, so compare the extra, not the totals)\n")
    print("| arm | " + " | ".join(f"S = {S}" for S in lens) + " |")
    print("|---|" + "---|" * len(lens))
    for a in arms:
        c = [max(mem[S, "C"]) for S in lens]
        row = [f"{max(mem[S, a]):.2f} ({max(mem[S, a]) - ci:+.2f}, {max(mem[S, a]) / ci - 1:+.1%})" if (S, a) in mem else ""
               for S, ci in zip(lens, c)]
        print(f"| {a} | " + " | ".join(row) + " |")
    for p in DROPSW_MEM:
        for i, name in enumerate(("native", "DropSW")):
            row = []
            for S in lens:
                if S not in DROPSW_MEM[p]:
                    row.append("")
                    continue
                n, d = DROPSW_MEM[p][S]
                v = (n, d)[i]
                row.append(f"{v:.1f}" if i == 0 else f"{v:.1f} ({v - n:+.1f}, {v / n - 1:+.1%}) {DROPSW[p][S][2]}")
            print(f"| DropSW {p} {name} | " + " | ".join(row) + " |")
if tune:
    print("\nPer-layer shapes (M x K x N): MLX's product / fused (ms) and speedup; * = used; products in"
          " groups (rows x columns) and the call's extra peak memory over MLX's (MB) when the arm has a budget;"
          " CPU rows = leading rows of A multiplied on MLX's CPU stream at the same time (\"+cpu\" arms)\n")
    print("| arm | M | K x N | MLX ms | fused ms | speedup | groups | extra MB | plan | CPU rows |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for a, M, K, N, tc, tf, sp, u, gr, ex, pl, mc in tune:
        print(f"| {a} | {M} | {K}x{N} | {tc} | {tf} | {sp}{'*' if u == '1' else ''} | {gr} | {ex} | {pl} | {mc} |")
if tuneerr:
    print("\nBF16 error of each plan over MLX's own (Gaussian inputs, FP32 reference), per shape\n")
    sh = list(dict.fromkeys(tuple(r[1:4]) for r in tuneerr))
    print("| plan | " + " | ".join("x".join(x) for x in sh) + " |")
    print("|---|" + "---|" * len(sh))
    tab = {}
    for pl, M, K, N, e, mc in tuneerr:
        tab.setdefault(pl if mc == "0" else f"{pl} ({mc} CPU rows)", {})[(M, K, N)] = e
    for pl, v in tab.items():
        print(f"| {pl} | " + " | ".join(v.get(x, "") for x in sh) + " |")
if tunegrp:
    print("\nEvery grouping measured (speedup over MLX's call / extra peak MB over it)\n")
    gl = list(dict.fromkeys(r[4] if r[9] == "0" else f"{r[4]} cpu {r[9]}" for r in tunegrp))
    print("| plan | M | K x N | " + " | ".join(gl) + " |")
    print("|---|---|---|" + "---|" * len(gl))
    rows = {}
    for plan, M, K, N, gr, tc, tf, sp, ex, mc in tunegrp:
        rows.setdefault((plan, M, K, N), {})[gr if mc == "0" else f"{gr} cpu {mc}"] = f"{sp} / {ex}"
    for (plan, M, K, N), v in rows.items():
        print(f"| {plan} | {M} | {K}x{N} | " + " | ".join(v.get(gr, "") for gr in gl) + " |")
