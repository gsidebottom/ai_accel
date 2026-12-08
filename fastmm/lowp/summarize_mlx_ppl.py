#!/usr/bin/env python3
"""Table from an mlx_ppl.py log: per arm, WikiText-2 perplexity, its difference from the BF16
classical model with a paired bootstrap 95% interval over chunks, mean top-1 agreement and mean KL
divergence from the classical model, and non-finite log-probabilities.

  summarize_mlx_ppl.py results/mlx_ppl_MODEL_DATE.txt
"""
import math
import random
import sys
from collections import defaultdict

KEPT = {"W": 7 / 8, "S": 7 / 8, "SWd": 7 / 8, "SW": 7 / 8, "D48": 48 / 64, "D48r": 48 / 64,
        "R336": 40 / 54, "R363": 40 / 54, "R633": 40 / 54, "C": 1.0}

OLD = {"D7": "SWd", "Q3": "SW"}      # names before 2026-12-03's move to the paper's (logs of that day)


def newname(plan):
    head, _, tail = plan.partition("+")
    return "/".join(OLD.get(x, x) for x in head.split("/")) + ("+" + tail if tail else "")


def kept(arm):
    if arm.startswith("model_"):
        return 1.0
    v = 1.0
    for lv in arm.split("+")[0].split("~")[0].split("^")[0].split("@")[0].split("/"):
        if lv not in KEPT:        # the planner's arms ("auto") mix plans per layer
            return float("nan")
        v *= KEPT[lv]
    return v


def main():
    per = defaultdict(dict)          # arm -> chunk -> (nll, ntok, agree, kl, nonfinite)
    order = []
    for ln in open(sys.argv[1]):
        f = ln.split()
        if ln.startswith("#") or len(f) != 8 or not f[0].isdigit():
            continue
        ci, arm = int(f[0]), newname(f[1])
        per[arm][ci] = (float(f[2]), int(f[3]), float(f[4]), float(f[5]), int(f[6]))
        if arm not in order:
            order.append(arm)
    base = per["C"]
    chunks = sorted(c for c in base if all(c in per[a] for a in order))
    rng = random.Random(1)
    boots = [[rng.choice(chunks) for _ in chunks] for _ in range(2000)]
    ppl = lambda arm, cs: math.exp(sum(per[arm][c][0] for c in cs) / sum(per[arm][c][1] for c in cs))
    print(f"{len(chunks)} chunks of {base[chunks[0]][1] + 1} tokens ({sum(base[c][1] for c in chunks)} predictions)\n")
    print("| arm | products kept | perplexity | change | 95% interval | top-1 agreement | KL | non-finite |")
    print("|---|---|---|---|---|---|---|---|")
    p0 = ppl("C", chunks)
    for arm in order:
        p = ppl(arm, chunks)
        d = sorted(ppl(arm, b) - ppl("C", b) for b in boots)
        agree = sum(per[arm][c][2] for c in chunks) / len(chunks)
        kl = sum(per[arm][c][3] for c in chunks) / len(chunks)
        nf = sum(per[arm][c][4] for c in chunks)
        print(f"| {arm} | {kept(arm):.3f} | {p:.4f} | {p - p0:+.4f} | [{d[50]:+.4f}, {d[1949]:+.4f}] | {agree:.4f} | {kl:.2e} | {nf} |")


if __name__ == "__main__":
    main()
