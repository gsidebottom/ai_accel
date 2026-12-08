"""Summary of check_meter.sh's log: for every minute the system telemetry published, the measured system power
against the sum of the component estimates over the same interval, by phase; then the least-squares line
system = base + slope * components over the minutes that lie wholly inside one phase.

usage: check_meter.py results/meter_check_DATE.txt"""
import sys

import numpy as np


def hms(s):
    h, m, sec = (int(x) for x in s.split(":"))
    return 3600 * h + 60 * m + sec


phases, rows, t_start, prev_t = [], [], None, 0.0
for line in open(sys.argv[1]):
    f = line.split()
    if line.startswith("# phase"):
        if t_start is None:
            t_start = hms(f[3])
        phases.append((f[2], hms(f[3]) - t_start))
    elif line.startswith("# system"):
        t, n, w, comp_j = float(f[2]), float(f[3]), float(f[5]), float(f[-2])
        rows.append((prev_t, t, n, w, comp_j / (t - prev_t)))
        prev_t = t

print("# minute: start s, end s, samples, system W (measured), components W (estimate), phase")
xs, ys = [], []
for a, b, n, w, c in rows[1:]:                      # the first line covers time before the watch began
    inside = [p for i, (p, t) in enumerate(phases[:-1]) if t <= a and b <= phases[i + 1][1]]
    ph = inside[0] if inside else "(spans two phases)"
    print(f"{a:8.1f} {b:8.1f} {n:4.0f} {w:8.3f} {c:8.3f}  {ph}")
    if inside:
        xs.append(c)
        ys.append(w)
xs, ys = np.array(xs), np.array(ys)
slope, base = np.polyfit(xs, ys, 1)
res = ys - (base + slope * xs)
print(f"# {len(xs)} minutes inside one phase: system = {base:.2f} W + {slope:.3f} x components; "
      f"residuals within [{res.min():.2f}, {res.max():.2f}] W")
