#!/usr/bin/env python3
"""Fast-scheme levels inside an LLM's linear layers on Apple's GPU (MLX), scored on WikiText-2.

Every nn.Linear of the model's layers (not the output head) computes x W^T through a plan of
levels (names of doc/matmul_mixed_levels.tex: SW = Strassen's 2x2 at DPS's accurate point in Q(sqrt3),
SWd = the same at DPS's dyadic point (no code in the paper), W = Winograd's variant, S = Strassen's original, D48 = DPS's <4x4x4:48> 262-operation program, D48r = its 315-operation
rational program), read from the same .slp programs as lowperr.rs.  A level's programs run fused:
in FP32, each output factor or block rounded once to the model's 16-bit type; the leaf products are
MLX's own GEMMs (16-bit operands, FP32 accumulation, 16-bit output), as DropSW's
(arXiv:2612.03052) are.  Prescaling, as lowperr: row (A's rows by powers of two, C's rows back), col
(A's columns and W's rows by inverse powers of two), rowcol, rowo (only rows whose max is >= 8x the median row's), or peel (DropSW: row 0 of each
sequence zeroed in the scheme's input and computed by the classical product).

  mlx_ppl.py gate                          checks: exact in FP32; BF16 error ratios against lowperr's
  mlx_ppl.py ppl MODEL_DIR WIKITEXT_PARQUET --arms C,W,W/W,D48,D48+row,... [--chunks 64] [--len 2048]
             [--ref fp32,fp16]             extra arms: the whole model cast to FP32 or FP16, classical

Per chunk and arm: summed negative log-likelihood of the next tokens, token count, top-1 agreement
with the BF16 classical model, and mean KL(classical || arm); summarize_mlx_ppl.py makes the table.
"""
import os
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LEVELS = {
    "W": ("lowp/winograd", 2, 7),
    "S": ("lowp/strassen", 2, 7),
    "SWd": ("schemes/opt/dps7", 2, 7),
    "SW": ("schemes/sw/q3", 2, 7),
    "D48": ("../dps48/plinopt/data/4x4x4_48_accurate_262", 4, 48),
    "D48r": ("../dps48/plinopt/data/4x4x4_48_rational", 4, 48),
}


def parse_slp(text):
    """-> [(lhs, compiled rhs)]: PLinOpt's syntax (+, -, *, / by constants, parentheses) is Python's"""
    out = []
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        lhs, rhs = ln.rstrip(";").split(":=")
        out.append((lhs.strip(), compile(rhs.strip(), "<slp>", "eval")))
    return out


class Level:
    def __init__(self, name):
        pre, self.g, self.r = LEVELS[name]
        self.name = name
        rd = lambda s: parse_slp(open(os.path.join(ROOT, f"{pre}_{s}.slp")).read())
        self.L, self.R, self.P = rd("L"), rd("R"), rd("P")


_LV = {}


def level(name):
    if name not in _LV:
        _LV[name] = Level(name)
    return _LV[name]


def run_prog(lines, ins, nout, dt):
    """the program in FP32, outputs rounded once to dt (a fused pass)"""
    env = {f"i{j}": x.astype(mx.float32) for j, x in enumerate(ins)}
    for lhs, code in lines:
        env[lhs] = eval(code, {"__builtins__": {}}, env)
    return [env[f"o{j}"].astype(dt) for j in range(nout)]


def mm(A, B, levels):
    if not levels:
        return A @ B
    lv = levels[0]
    g = lv.g
    (M, K), N = A.shape, B.shape[1]
    mb, kb, nb = M // g, K // g, N // g
    Ab = [A[i * mb:(i + 1) * mb, j * kb:(j + 1) * kb] for i in range(g) for j in range(g)]
    Bb = [B[i * kb:(i + 1) * kb, j * nb:(j + 1) * nb] for i in range(g) for j in range(g)]
    Lf = run_prog(lv.L, Ab, lv.r, A.dtype)
    Rf = run_prog(lv.R, Bb, lv.r, B.dtype)
    Pm = [mm(l, r, levels[1:]) for l, r in zip(Lf, Rf)]
    Cb = run_prog(lv.P, Pm, g * g, A.dtype)
    return mx.concatenate([mx.concatenate(Cb[i * g:(i + 1) * g], axis=1) for i in range(g)], axis=0)


def pow2_inv(maxabs):
    """2^-floor(log2 m) as exact FP32 powers of two, built from the exponent bits"""
    e = mx.floor(mx.log2(mx.maximum(maxabs.astype(mx.float32), 1e-30))).astype(mx.int32)
    e = mx.clip(e, -126, 126)
    return mx.left_shift(127 - e, 23).view(mx.float32)


def scheme_matmul(A, B, levels, pre, seq_len):
    dt = A.dtype
    if pre in ("col", "rowcol"):
        cs = pow2_inv(mx.max(mx.abs(A), axis=0))
        A = (A.astype(mx.float32) * cs).astype(dt)
        B = (B.astype(mx.float32) / cs[:, None]).astype(dt)
    rs = None
    if pre in ("row", "rowcol"):
        rs = pow2_inv(mx.max(mx.abs(A), axis=1))[:, None]
        A = (A.astype(mx.float32) * rs).astype(dt)
    if pre == "rowo":
        rmax = mx.max(mx.abs(A), axis=1).astype(mx.float32)
        med = mx.sort(rmax)[rmax.shape[0] // 2]
        rs = mx.where(rmax >= 8 * med, pow2_inv(rmax / med), 1.0)[:, None]
        A = (A.astype(mx.float32) * rs).astype(dt)
    if pre == "peel":
        first = mx.arange(A.shape[0]) % seq_len == 0
        C = mm(mx.where(first[:, None], mx.zeros_like(A), A), B, levels)
        return mx.where(first[:, None], A @ B, C)
    C = mm(A, B, levels)
    if rs is not None:
        C = (C.astype(mx.float32) / rs).astype(dt)
    return C


def parse_arm(arm):
    """'D48/SWd+row' -> (levels, prescale)"""
    plan, _, pre = arm.partition("+")
    levels = [level(n) for n in plan.split("/") if n != "C"]
    return levels, (pre or "none")


STATE = {"levels": [], "pre": "none", "skip": set(), "seq_len": 1, "fallbacks": 0}
_orig_linear_call = nn.Linear.__call__


def _linear_call(self, x):
    levels = STATE["levels"]
    if not levels or id(self) in STATE["skip"]:
        return _orig_linear_call(self, x)
    shp = x.shape
    A = x.reshape(-1, shp[-1])
    B = self.weight.T
    div = 1
    for lv in levels:
        div *= lv.g
    if A.shape[0] % div or A.shape[1] % div or B.shape[1] % div:
        STATE["fallbacks"] += 1
        return _orig_linear_call(self, x)
    C = scheme_matmul(A, B, levels, STATE["pre"], STATE["seq_len"])
    if "bias" in self:
        C = C + self["bias"]
    return C.reshape(*shp[:-1], C.shape[-1])


nn.Linear.__call__ = _linear_call


# ------------------------------------------------------------------ gate

def gate():
    rng = np.random.default_rng(7)
    print("# exactness in FP32 (relative Frobenius against FP32 classical; ~1e-6 expected)")
    a = rng.standard_normal((512, 1024)).astype(np.float32)
    b = rng.standard_normal((1024, 768)).astype(np.float32)
    A, B = mx.array(a), mx.array(b)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    for arm in ["C", "W", "W/W", "S", "SWd", "SWd/SWd", "SW", "D48", "D48r", "D48/SWd", "D48+row", "D48+col", "D48+rowo", "W/W+peel"]:
        levels, pre = parse_arm(arm)
        c = np.array(scheme_matmul(A, B, levels, pre, 512) if levels else A @ B).astype(np.float64)
        print(f"{arm:10s} {np.linalg.norm(c - ref) / np.linalg.norm(ref):.2e}")
    print("# BF16, 4096^3 N(0,1) A, N(0,1/K) B: error / classical error (lowperr fused, exact 16-bit inputs:"
          " W 4.59, W/W 12.7, SWd 3.23, SWd/SWd 6.09, D48 4.94, D48/SWd 9.99)")
    n = 4096
    A = mx.array(rng.standard_normal((n, n)).astype(np.float32)).astype(mx.bfloat16)
    B = mx.array((rng.standard_normal((n, n)) / np.sqrt(n)).astype(np.float32)).astype(mx.bfloat16)
    a64 = np.array(A.astype(mx.float32)).astype(np.float64)
    b64 = np.array(B.astype(mx.float32)).astype(np.float64)
    ref = a64 @ b64
    nref = np.linalg.norm(ref)
    err = lambda C: np.linalg.norm(np.array(C.astype(mx.float32)).astype(np.float64) - ref) / nref
    e0 = err(A @ B)
    print(f"C          {e0:.4e}")
    for arm in ["W", "W/W", "SWd", "SWd/SWd", "D48", "D48/SWd"]:
        levels, pre = parse_arm(arm)
        e = err(scheme_matmul(A, B, levels, pre, n))
        print(f"{arm:10s} {e:.4e}  ratio {e / e0:.2f}")


# ------------------------------------------------------------------ perplexity

def ppl(model_dir, parquet, arms, nchunks, L, refs):
    import pyarrow.parquet as pq
    from mlx_lm import load
    from mlx.utils import tree_map

    model, tok = load(model_dir)
    for name in ("lm_head",):
        if name in model:
            STATE["skip"].add(id(model[name]))
    text = "\n\n".join(pq.read_table(parquet).column("text").to_pylist())
    ids = tok.encode(text)
    nchunks = min(nchunks, len(ids) // L)
    print(f"# model {model_dir} tokens {len(ids)} chunks {nchunks} x {L} arms {arms} refs {refs}", flush=True)
    others = {}
    for r in refs:
        m2, _ = load(model_dir)
        dt = {"fp32": mx.float32, "fp16": mx.float16}[r]
        m2.update(tree_map(lambda p: p.astype(dt) if mx.issubdtype(p.dtype, mx.floating) else p, m2.parameters()))
        others[r] = m2
    STATE["seq_len"] = L
    print("# chunk arm nll_sum ntok agree_top1 kl_mean nonfinite secs", flush=True)
    for ci in range(nchunks):
        x = mx.array(ids[ci * L:(ci + 1) * L])[None]
        tgt = x[0, 1:]
        STATE["levels"], STATE["pre"] = [], "none"
        lp0 = nn.log_softmax(model(x)[0].astype(mx.float32), axis=-1)
        top0 = mx.argmax(lp0, axis=-1)
        p0 = mx.exp(lp0)
        mx.eval(lp0, top0, p0)

        def score(name, lp, t0):
            nll = -mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1).sum()
            agree = (mx.argmax(lp, axis=-1) == top0).astype(mx.float32).mean()
            kl = (p0 * (lp0 - lp)).sum(axis=-1).mean()
            nonfinite = (~mx.isfinite(lp)).sum()
            mx.eval(nll, agree, kl, nonfinite)
            print(f"{ci} {name} {nll.item():.6f} {L - 1} {agree.item():.6f} {kl.item():.6e} {nonfinite.item()} "
                  f"{time.time() - t0:.2f}", flush=True)

        t0 = time.time()
        score("C", lp0, t0)
        for arm in arms:
            if arm == "C":
                continue
            STATE["levels"], STATE["pre"] = parse_arm(arm)
            t0 = time.time()
            lp = nn.log_softmax(model(x)[0].astype(mx.float32), axis=-1)
            score(arm, lp, t0)
        STATE["levels"], STATE["pre"] = [], "none"
        for r, m2 in others.items():
            t0 = time.time()
            lp = nn.log_softmax(m2(x)[0].astype(mx.float32), axis=-1)
            score(f"model_{r}", lp, t0)
    print(f"# fallbacks to classical (indivisible shapes): {STATE['fallbacks']}")
    print("# MLXPPL_DONE", flush=True)


def opt(args, key, default):
    return args[args.index(key) + 1] if key in args else default


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "gate":
        gate()
    elif a[0] == "ppl":
        refs = [r for r in opt(a, "--ref", "").split(",") if r]
        ppl(a[1], a[2], opt(a, "--arms", "C").split(","), int(opt(a, "--chunks", "64")), int(opt(a, "--len", "2048")), refs)
