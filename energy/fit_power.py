#!/usr/bin/env python3
"""Measured system power against the component estimates, over the `power` lines of result logs.

    fit_power.py LOG...

Reads the lines of fastmm/lowp's power commands (mlx_prefill.py, mlx_specdec.py: the five channels follow
a "|"; mlx_ternrow.py: one line per minute) and adds the idle minute of the meter check.  Prints for each
reading the ratio system / components and the error of the meter check's line (3.17 W + 1.677 x components),
then the least-squares fit system = a + b CPU + c GPU + d (DRAM + AMCC + DCS).
"""
import sys
import numpy as np

# the idle phase of results/meter_check_2026-12-08.txt: 4.57 W measured, the channels' means
rows = [("idle (meter check)", 4.57, [0.38, 0.02, 0.21, 0.28, 0.10])]
for f in sys.argv[1:]:
    for line in open(f):
        t = line.split()
        if not t or t[0] != "power":
            continue
        if "|" in t:
            rows.append((f"{t[1]} {t[2]}", float(t[3]), [float(x) for x in t[t.index("|") + 1:][:5]]))
        else:
            rows.append((f"{t[1]} minute {t[2]}", float(t[5]), [float(x) for x in t[9:14]]))
y = np.array([r[1] for r in rows])
C = np.array([r[2] for r in rows])
for (name, w, c), comp in zip(rows, C.sum(1)):
    print(f"{name:24s} system {w:6.2f} W  components {comp:6.2f} W  ratio {w / comp:5.2f}  "
          f"system - line {w - 3.17 - 1.677 * comp:+6.2f} W")
A = np.column_stack([np.ones(len(y)), C[:, 0], C[:, 1], C[:, 2:].sum(1)])
b = np.linalg.lstsq(A, y, rcond=None)[0]
r = y - A @ b
print(f"fit over {len(y)} readings: system = {b[0]:+.2f} W + {b[1]:.2f} CPU + {b[2]:.2f} GPU + {b[3]:.2f} memory; "
      f"residuals {r.min():+.1f} to {r.max():+.1f} W")
