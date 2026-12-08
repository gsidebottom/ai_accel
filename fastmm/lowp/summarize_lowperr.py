#!/usr/bin/env python3
"""Tables from a lowperr log (results/lowperr_DATE.txt): each plan's error divided by the classical
product's on the same inputs (mean over seeds), with the error model's prediction (the product of
the levels' amplification ratios, gen_kernels.err_consts).

  summarize_lowperr.py results/lowperr_DATE.txt [--md]
"""
import sys
from collections import defaultdict
from statistics import mean

AMP = {"W": 3.0, "S": 2.449, "SWd": 2.084, "SW": 1.871, "D48": 2.828, "D48r": 4.0}
KEPT = {"W": 7 / 8, "S": 7 / 8, "SWd": 7 / 8, "SW": 7 / 8, "D48": 48 / 64, "D48r": 48 / 64}
NAME = {"W": "Winograd", "S": "Strassen", "SWd": "DPS dyadic", "SW": "DPS Q(sqrt3)", "D48": "D48 (262-op)",
        "D48r": "D48 rational (315-op)"}

OLD = {"D7": "SWd", "Q3": "SW"}      # names before 2026-12-03's move to the paper's (logs of that day)


def newname(plan):
    head, _, tail = plan.partition("+")
    return "/".join(OLD.get(x, x) for x in head.split("/")) + ("+" + tail if tail else "")


def pred(plan, table):
    v = 1.0
    for lv in plan.split("+")[0].split("/"):
        if lv != "C":
            v *= table[lv]
    return v


def main():
    rows = defaultdict(list)
    for ln in open(sys.argv[1]):
        if ln.startswith("#") or not ln.strip():
            continue
        f = ln.split()
        shape, dist, seed, prec, mode, plan = f[:6]
        plan = newname(plan)
        e16, rest16, max16, e32, nf = map(float, f[6:11])
        rows[(shape, dist, prec, mode, plan)].append((e16, rest16, max16, e32, nf))
    shapes = sorted({k[0] for k in rows}, key=lambda s: [int(x) for x in s.split("x")])
    plans = []
    for k in rows:
        if k[4] not in plans:
            plans.append(k[4])
    for prec in ("bf16", "fp16"):
        for dist in [d for d in ("gauss", "bos", "chan", "boschan") if any(k[1] == d and k[2] == prec for k in rows)]:
            col = 1 if "bos" in dist else 0     # bos: the rows other than the <bos> row
            print(f"\n## {prec}, {dist}: error / classical error (relative Frobenius{', rows other than row 0' if 'bos' in dist else ''}), mean of seeds")
            hdr = ["plan", "kept", "model"] + [f"{s} fused" for s in shapes] + [f"{shapes[0]} unfused", f"{shapes[0]} f32ref (all rows)", "nonfinite"]
            print("| " + " | ".join(hdr) + " |")
            print("|" + "---|" * len(hdr))
            for plan in plans:
                cells = [plan, f"{pred(plan, KEPT):.3f}", f"{pred(plan, AMP):.2f}"]
                nf = 0
                for s in shapes:
                    c = rows.get((s, dist, prec, "-", "C"))
                    p = rows.get((s, dist, prec, "-" if plan == "C" else "fused", plan))
                    if not c or not p:
                        cells.append("")
                        continue
                    nf += sum(x[4] for x in p)
                    r = mean(x[col] for x in p) / mean(x[col] for x in c)
                    cells.append(f"{r:.2f}" + (f" ({mean(x[col] for x in c):.2e})" if plan == "C" else ""))
                s = shapes[0]
                c = rows.get((s, dist, prec, "-", "C"))
                u = rows.get((s, dist, prec, "unfused", plan))
                cells.append(f"{mean(x[col] for x in u) / mean(x[col] for x in c):.2f}" if u else "")
                p = rows.get((s, dist, prec, "-" if plan == "C" else "fused", plan))
                if not p or not c:
                    continue
                cells.append(f"{mean(x[3] for x in p) / mean(x[3] for x in c):.2f}" + (f" ({mean(x[3] for x in c):.2e})" if plan == "C" else ""))
                for s in shapes:
                    u = rows.get((s, dist, prec, "unfused", plan))
                    if u:
                        nf += sum(x[4] for x in u)
                cells.append(str(int(nf)))
                print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
