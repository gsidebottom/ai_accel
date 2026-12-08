#!/usr/bin/env python
"""Where the time and the energy of Qwen3 inference on MLX go, by operation class, with mlx-lm's own model
code and no scheme: the map that bounds what a faster matrix product can gain in each regime.

  mlx_opmap.py micro [--secs 4]
      power of one arithmetic-bound and two bandwidth-bound GPU operations: joules per FLOP and per byte
  mlx_opmap.py map MODEL_DIR PARQUET [--prefill 2048,8192] [--chunk 2048] [--decode-ctx 512,8192]
                   [--rows 4,16,64] [--rounds 2] [--steps 32]
      prefill of S tokens as mlx-lm's generate_step does it (chunks of --chunk tokens through the KV cache, the
      output head on the last token only), decode steps of one token, and steps of k rows after a context (the
      verification step of speculative decoding; all k rows of logits)

Each regime runs in three modes:
  plain   the unmodified model, one time and one energy reading around the whole run: THE reference numbers.
  one     every linear layer and the attention call (mx.fast.scaled_dot_product_attention) is evaluated on its
          own (mx.eval before and after) and its wall time accumulated per class.  The forced evaluations cost
          time; the line `instrumented/plain` gives the factor.
  split   as `one`, with the attention call replaced by its three steps, each evaluated on its own: the product
          Q K^T, mask and softmax, the product with V.  The last-token logits are compared with plain's.
Classes:
  lin q|k|v|o, lin gate|up|down   the linear layers (matrix products X W)
  attention                       mx.fast.scaled_dot_product_attention; in `split`: QK^T, mask+softmax, AV
  attn elementwise                the norms of Q and K, RoPE, KV-cache update, reshapes
  norm+residual, swiglu           the rest of a block
  head                            final norm, the output head on the last row(s), argmax
Energy: joules of the IOReport component estimates (energy/ioenergy.c: CPU, GPU, and DRAM + AMCC + DCS for the
memory), read around whole plain runs.  A read costs about 3 ms, so the classes get wall time only.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "energy"))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

from ioenergy import Meter  # noqa: E402

ELT_ATT, ELT_BLK, ACT, HEAD, CACHE = "attn elementwise", "norm+residual", "swiglu", "head", "cache eval"
GROUPS = [("linear layers, attention (q k v o)", ("lin q", "lin k", "lin v", "lin o")),
          ("linear layers, MLP (gate up down)", ("lin gate", "lin up", "lin down")),
          ("attention products and softmax", ("attention", "QK^T", "mask+softmax", "AV")),
          ("elementwise, norms, cache", (ELT_ATT, ELT_BLK, ACT, CACHE)),
          ("head (final norm, output head)", (HEAD,))]


class Probe:
    """accumulates wall time and the number of marks per class between marks"""

    def __init__(self):
        self.on, self.acc = False, {}

    def start(self):
        self.acc, self.on = {}, True
        self.t = time.perf_counter()

    def mark(self, cls):
        t = time.perf_counter()
        a = self.acc.setdefault(cls, [0.0, 0])
        a[0] += t - self.t
        a[1] += 1
        self.t = t

    def stop(self):
        self.on = False
        return self.acc


P = None  # the Probe, set in main


class Timed:
    """a linear layer evaluated on its own: what is pending before it goes to `pending`, the layer to `cls`"""

    def __init__(self, inner, cls, pending):
        self.inner, self.cls, self.pending = inner, cls, pending

    def __call__(self, x):
        if not P.on:
            return self.inner(x)
        mx.eval(x)
        P.mark(self.pending)
        y = self.inner(x)
        mx.eval(y)
        P.mark(self.cls)
        return y


SDPA = {"mode": "one", "orig": None}


def sdpa(queries, keys, values, cache, scale, mask, sinks=None):
    orig = SDPA["orig"]
    if not P.on:
        return orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
    mx.eval(queries, keys, values)
    P.mark(ELT_ATT)
    if SDPA["mode"] == "one":
        out = orig(queries, keys, values, cache=cache, scale=scale, mask=mask, sinks=sinks)
        mx.eval(out)
        P.mark("attention")
        return out
    from mlx_lm.models.base import create_causal_mask
    B, H, L, D = queries.shape
    Hk, S = keys.shape[1], keys.shape[2]
    g = H // Hk                                                    # grouped-query attention: g query heads a key head
    k = mx.repeat(keys, g, axis=1) if g > 1 else keys
    v = mx.repeat(values, g, axis=1) if g > 1 else values
    mx.eval(k, v)
    P.mark(ELT_ATT)
    s = (queries * scale) @ k.swapaxes(-1, -2)                     # [B, H, L, S]: every one of the L x S scores
    mx.eval(s)
    P.mark("QK^T")
    if mask is not None:
        if isinstance(mask, str):
            mask = create_causal_mask(L, offset=S - L)
        if mask.dtype == mx.bool_:
            s = mx.where(mask, s, mx.array(float("-inf"), dtype=s.dtype))
        else:
            s = s + mask
    w = mx.softmax(s, axis=-1, precise=True)
    mx.eval(w)
    P.mark("mask+softmax")
    out = w @ v
    mx.eval(out)
    P.mark("AV")
    return out


def instrument(model):
    import importlib
    mod = importlib.import_module(type(model).__module__)
    SDPA["orig"] = mod.scaled_dot_product_attention
    mod.scaled_dot_product_attention = sdpa
    for blk in model.model.layers:
        a, m = blk.self_attn, blk.mlp
        for name, pend in (("q_proj", ELT_BLK), ("k_proj", ELT_BLK), ("v_proj", ELT_BLK), ("o_proj", ELT_ATT)):
            object.__setattr__(a, "_" + name, a[name])       # keep the layer; the wrapper takes its attribute name
            a.pop(name)
            object.__setattr__(a, name, Timed(getattr(a, "_" + name), "lin " + name[0], pend))
        for name, pend in (("gate_proj", ELT_BLK), ("up_proj", ELT_BLK), ("down_proj", ACT)):
            object.__setattr__(m, "_" + name, m[name])
            m.pop(name)
            object.__setattr__(m, name, Timed(getattr(m, "_" + name), "lin " + name.split("_")[0], pend))


# ---------------------------------------------------------------------------------------------------- regimes

def prefill(model, ids, chunk):
    """as mlx-lm's generate_step: chunks through the cache (only the cache is evaluated), then the last token"""
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model)
    S, i = ids.shape[0], 0
    while S - i > 1:
        n = min(chunk, S - i - 1)
        model(ids[None, i:i + n], cache=cache)
        mx.eval([c.state for c in cache])
        if P.on:
            P.mark(CACHE)
        i += n
        mx.clear_cache()
    logits = model(ids[None, i:], cache=cache)[0, -1]
    mx.eval(logits)
    if P.on:
        P.mark(HEAD)
    return logits, cache


def decode(model, cache, y, steps):
    """`steps` greedy steps of one token; the cache is trimmed back afterwards, so every run has the same context"""
    from mlx_lm.models.cache import trim_prompt_cache
    for _ in range(steps):
        y = mx.argmax(model(y.reshape(1, 1), cache=cache)[0, -1])
        mx.eval(y)
        if P.on:
            P.mark(HEAD)
    trim_prompt_cache(cache, steps)
    return y


def rows_step(model, cache, toks):
    """one call of k rows after the context, all k rows of logits; the cache is trimmed back afterwards"""
    from mlx_lm.models.cache import trim_prompt_cache
    out = model(toks[None], cache=cache)
    mx.eval(out)
    if P.on:
        P.mark(HEAD)
    trim_prompt_cache(cache, toks.shape[0])
    return out


def run_modes(meter, fn, rounds, warm=True):
    """fn() once to warm up (if warm), then: plain x rounds (least time kept), one, split.  Returns
    (plain seconds, plain joules vector, result of plain, {mode: (acc, seconds)}, {mode: result})"""
    if warm:
        fn()
    best = None
    for _ in range(rounds):
        e0 = meter.read()
        t0 = time.perf_counter()
        r = fn()
        dt = time.perf_counter() - t0
        e = meter.read() - e0
        if best is None or dt < best[0]:
            best = (dt, e, r)
    accs, rs = {}, {}
    for mode in ("one", "split"):
        SDPA["mode"] = mode
        P.start()
        t0 = time.perf_counter()
        rs[mode] = fn()
        dt = time.perf_counter() - t0
        accs[mode] = (P.stop(), dt)
    return best[0], best[1], best[2], accs, rs


def fmt_e(e):
    return " ".join(f"{s} {x:.3f}" for s, x in zip(Meter.SHORT, e))


def report(tag, unit_n, unit, dt, e, accs):
    """tag: regime label; unit_n tokens (or calls) the run covers"""
    tot = float(e.sum())
    print(f"plain {tag}: {dt * 1e3:.1f} ms, {tot:.2f} J ({tot / dt:.1f} W) = {dt * 1e3 / unit_n:.3f} ms and "
          f"{tot * 1e3 / unit_n:.2f} mJ per {unit}; joules: {fmt_e(e)}")
    for mode, (acc, dti) in accs.items():
        s = sum(a[0] for a in acc.values())
        print(f"  mode {mode}: instrumented/plain {dti / dt:.3f}; classes sum to {s * 1e3:.1f} ms")
        for cls, a in sorted(acc.items(), key=lambda kv: -kv[1][0]):
            print(f"    class {tag} {mode} | {cls:18s} | {a[0] * 1e3:10.2f} ms | {100 * a[0] / s:5.1f}% | {a[1]} marks")
        for g, members in GROUPS:
            gt = sum(acc[c][0] for c in members if c in acc)
            print(f"    group {tag} {mode} | {g:36s} | {gt * 1e3:10.2f} ms | {100 * gt / s:5.1f}%")
    sys.stdout.flush()


def cmd_map(args):
    from mlx_lm import load
    import pyarrow.parquet as pq
    global P
    meter = Meter()
    P = Probe()
    model, tok = load(args.model)
    ids = tok.encode("\n\n".join(pq.read_table(args.parquet).column("text").to_pylist()))
    a = model.args
    print(f"# mlx_opmap map {args.model} mlx {mx.__version__} {time.ctime()}")
    print(f"# layers {a.num_hidden_layers} width {a.hidden_size} mlp {a.intermediate_size} heads "
          f"{a.num_attention_heads} kv heads {a.num_key_value_heads} head dim {a.head_dim} vocabulary {a.vocab_size}; "
          f"weights {model.model.layers[0].mlp.gate_proj.weight.dtype}; prefill chunk {args.chunk}; rounds {args.rounds}")
    instrument(model)
    e0, t0 = meter.read(), time.perf_counter()
    time.sleep(4)
    idle = (meter.read() - e0) / (time.perf_counter() - t0)
    print(f"# idle watts over 4 s (not subtracted below): {fmt_e(idle)} sum {idle.sum():.3f}", flush=True)

    for mode in ("one", "split"):              # compile every kernel the instrumented modes use
        SDPA["mode"] = mode
        P.start()
        prefill(model, mx.array(ids[1000:1300]), 128)
        P.stop()
    for S in args.prefill:
        p = mx.array(ids[1000:1000 + S])
        dt, e, r, accs, rs = run_modes(meter, lambda: prefill(model, p, args.chunk)[0], args.rounds, warm=False)
        report(f"prefill S={S}", S, "token", dt, e, accs)
        lp = nn.log_softmax(r.astype(mx.float32))
        top2 = mx.sort(r.astype(mx.float32))[-2:]
        for mode in ("one", "split"):          # `one` evaluates the same graph in pieces: it must give plain's bits
            x = rs[mode].astype(mx.float32)
            kl = (mx.exp(lp) * (lp - nn.log_softmax(x))).sum().item()
            print(f"  check prefill S={S}: {mode} against plain, last-token logits: max |difference| "
                  f"{mx.abs(r.astype(mx.float32) - x).max().item():.4f}, KL {kl:.2e} nats, same top token "
                  f"{bool((mx.argmax(r) == mx.argmax(x)).item())} (plain's top two logits differ by "
                  f"{(top2[1] - top2[0]).item():.4f})", flush=True)
        mx.clear_cache()

    for C in args.decode_ctx:
        p = mx.array(ids[1000:1000 + C])
        logits, cache = prefill(model, p, args.chunk)
        y = mx.argmax(logits)
        dt, e, _, accs, _ = run_modes(meter, lambda: decode(model, cache, y, args.steps), args.rounds)
        report(f"decode after {C}", args.steps, "token", dt, e, accs)
        for k in args.rows:
            toks = mx.array(ids[1000 + C:1000 + C + k])
            dt, e, _, accs, _ = run_modes(meter, lambda: rows_step(model, cache, toks), max(args.rounds, 3))
            report(f"rows k={k} after {C}", k, "row", dt, e, accs)
        del cache
        mx.clear_cache()
    print("# MLX_OPMAP_DONE", flush=True)


def cmd_micro(args):
    meter = Meter()
    print(f"# mlx_opmap micro mlx {mx.__version__} {time.ctime()}; each loop {args.secs} s; component watts from IOReport")
    bf = mx.bfloat16

    def rnd(*s):
        return mx.random.normal(s).astype(bf)

    A, B = rnd(2048, 4096), rnd(4096, 12288)
    x1 = rnd(1, 4096)
    X, Y = rnd(8192, 12288), rnd(8192, 12288)
    mx.eval(A, B, x1, X, Y)
    ops = [("idle", None, 0, 0),
           ("gemm 2048x4096x12288 bf16", lambda: A @ B, 2 * 2048 * 4096 * 12288, 2 * (2048 * 4096 + 4096 * 12288 + 2048 * 12288)),
           ("matvec 1x4096x12288 bf16", lambda: x1 @ B, 2 * 4096 * 12288, 2 * 4096 * 12288),
           ("add 8192x12288 bf16", lambda: X + Y, 8192 * 12288, 3 * 2 * 8192 * 12288),
           ("idle", None, 0, 0)]
    print("# op | calls | ms per call | GFLOP/s | GB/s of operands and result | watts: " + " ".join(Meter.SHORT) + " sum")
    res = {}
    for name, f, flops, nbytes in ops:
        if f is not None:
            for _ in range(3):
                mx.eval(f())
        e0, t0, n = meter.read(), time.perf_counter(), 0
        while time.perf_counter() - t0 < args.secs:
            if f is None:
                time.sleep(0.05)
            else:
                mx.eval(f())
            n += 1
        dt = time.perf_counter() - t0
        w = (meter.read() - e0) / dt
        res.setdefault(name, []).append((w, flops * n / dt, nbytes * n / dt))
        print(f"{name:28s} | {n:6d} | {dt / n * 1e3:9.3f} | {flops * n / dt / 1e9:9.1f} | {nbytes * n / dt / 1e9:7.1f} | "
              + " ".join(f"{x:7.3f}" for x in w) + f" {w.sum():7.3f}", flush=True)
    idle = np.mean([r[0] for r in res["idle"]], axis=0)
    print(f"# above idle ({idle.sum():.3f} W, mean of the two idle loops):")
    for name, rs in res.items():
        if name == "idle":
            continue
        w, fr, br = rs[0]
        d = w - idle
        print(f"# {name}: {d.sum():.2f} W ({fmt_e(d)}); {d.sum() / fr * 1e12:.2f} pJ per FLOP; "
              f"{d.sum() / br * 1e9:.3f} J per GB of operands and result; memory channels (DRAM+AMCC+DCS) "
              f"{100 * d[2:].sum() / d.sum():.0f}% of it")
    print("# MLX_OPMAP_DONE", flush=True)


def ints(s):
    return [int(x) for x in s.split(",") if x]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("micro")
    m.add_argument("--secs", type=float, default=4.0)
    g = sub.add_parser("map")
    g.add_argument("model")
    g.add_argument("parquet")
    g.add_argument("--prefill", type=ints, default=[2048, 8192])
    g.add_argument("--chunk", type=int, default=2048)
    g.add_argument("--decode-ctx", type=ints, default=[512, 8192])
    g.add_argument("--rows", type=ints, default=[4, 16, 64])
    g.add_argument("--rounds", type=int, default=2)
    g.add_argument("--steps", type=int, default=32)
    args = ap.parse_args()
    {"micro": cmd_micro, "map": cmd_map}[args.cmd](args)
