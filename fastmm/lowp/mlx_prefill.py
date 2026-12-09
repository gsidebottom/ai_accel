#!/usr/bin/env python3
"""Prefill time (time to first token) of an LLM in mlx-lm with the fused Metal scheme levels of
mlx_fused.py in its linear layers, against the unmodified model; DropSW's measurement (arXiv:2612.03052,
Section 6 and Table 6): mlx-lm's own generate_step with max_tokens=1, timed from the call to the
first sampled token (KV-cache allocation and writes and the output head included), one prefill
step for prompts up to 8192 tokens and 4096-token steps beyond.

An arm is a plan of mlx_fused.py ("D48", "W/W", ...) with "+peel" for DropSW's handling of the
first token: in the first prefill step (cache offset 0) row 0 of every linear layer's input is left
out of the scheme and its output row computed classically; and "~MB" for a budget of extra peak
memory per layer call: the products are computed in groups (Fused.linear's mg x ng) and the tune
step picks, per shape, the fastest grouping whose extra peak (measured in the call alone, over MLX's
own call) is within the budget ("D48+peel~256").  Each layer A W^T runs the plan only where the
tune step found the fused product faster than MLX's own for that shape (M, K, N); everything else
(and the output head) is the unmodified model.  Ungrouped sibling layers with the same input
(q/k/v, gate/up) form the left factors once.  No weight factors are stored: they are formed in
every call, as DropSW does, so the model needs no extra memory at rest.

  mlx_prefill.py gate
  mlx_prefill.py tune  --plans D48+peel,... --ms 2048,4096,8192 [--model-shapes 4096x4096,...]
  mlx_prefill.py ttft MODEL_DIR WIKITEXT_PARQUET --arms C,D48+peel,... --lens 2048,4096,8192,16384
                      [--rounds 3]
  mlx_prefill.py ppl  MODEL_DIR WIKITEXT_PARQUET --arms C,D48+peel,... [--chunks 32 --len 2048]
                      (every eligible layer on the plan, for the timed code's accuracy; output in
                      mlx_ppl.py's format for summarize_mlx_ppl.py)
"""
import argparse
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402

import mlx_fused as mf  # noqa: E402

STATE = {"f": None, "on": False, "arm": "C", "peel": False, "eval": False, "aeval": False, "peel_now": False, "use": {}, "force": False,
         "skip": set(), "shared": None, "calls": [0, 0]}
GROUPS = [(1, 1), (2, 1), (4, 1), (8, 1), (2, 2), (4, 2), (4, 4), (8, 4)]
# "+cpu" arms: fractions of the rows of A tried on MLX's CPU stream (rounded to 32 rows)
CPU_FRACS = [0.125, 0.1875, 0.25, 0.28125, 0.3125, 0.34375, 0.375]
_orig_linear_call = nn.Linear.__call__
_FUSED = {}


def fused(plan):
    if plan not in _FUSED:
        _FUSED[plan] = mf.Fused(plan)
    return _FUSED[plan]


ARM = re.compile(r"^(?P<plan>[^+~^@]+)(?P<flags>(\+[a-z]+)*)(~(?P<bud>[0-9.]+))?(\^(?P<err>[0-9.]+))?"
                 r"(@(?P<lim>[0-9.]+))?$")
# the planner's candidates for an "auto" arm (set from --auto)
AUTO = ["D48", "W/W", "SWd/SWd", "R336", "R363", "R633"]


def _arm(arm):
    m = ARM.match(arm)
    assert m, f"bad arm {arm}"
    return m


def parse_arm(arm):
    """an arm is PLAN[+peel][+cpu][+eval|+aeval][~MB][^ERR][@GB]: "D48+peel+eval~256" -> ("D48", True,
    256.0); no "~": unlimited (None).  PLAN "auto": the planner picks a plan of AUTO per shape.
    "+cpu": the first mc rows of A are multiplied classically on MLX's CPU stream (Accelerate, BF16,
    the matrix units) at the same time as the GPU runs the plan on the others; the tune step picks mc
    per shape from CPU_FRACS (or 0).  PLAN "C" with "+cpu": the GPU part is MLX's own product.
    "+eval" (read by set_arm) evaluates every fused call's output at once (mx.eval), so its factors
    and products are freed before the next layer is built; without it the prefill step is one lazy
    graph and several layers' buffers can be live together"""
    m = _arm(arm)
    return m["plan"], "peel" in arm_flags(arm), (float(m["bud"]) if m["bud"] else None)


def arm_flags(arm):
    return set(_arm(arm)["flags"].split("+")[1:])


def arm_err(arm):
    """"^6": only plans whose BF16 error (Gaussian inputs, tune step) is at most 6x MLX's own"""
    e = _arm(arm)["err"]
    return float(e) if e else None


def arm_plans(arm):
    plan = parse_arm(arm)[0]
    return AUTO if plan == "auto" else [plan]


def arm_limit(arm):
    """"...@0.25": MLX's memory limit set to the unmodified model's peak at this length + 0.25 GB.
    Past the limit MLX's evaluation waits for queued GPU work to finish (freeing its buffers) before
    encoding more, instead of draining the GPU after every layer as +eval does"""
    lim = _arm(arm)["lim"]
    return float(lim) if lim else None


def set_arm(arm):
    plan, peel, _ = parse_arm(arm)
    STATE["f"] = None if plan in ("C", "auto") else fused(plan)
    STATE["on"] = plan != "C" or "cpu" in arm_flags(arm)
    STATE["arm"] = arm
    STATE["peel"] = peel
    STATE["eval"] = "eval" in arm_flags(arm)
    STATE["aeval"] = "aeval" in arm_flags(arm)
    STATE["shared"] = None


def split_linear(A, W, plan, peel, grp, mc, F=None):
    """A W^T with rows [0, mc) on MLX's CPU stream and rows [mc, M) on the GPU (the plan, or MLX's own
    product for plan "C"); row 0 is in the CPU part when mc > 0, so the GPU part is not peeled"""
    if mc == 0:
        if plan == "C":
            return A @ W.T
        return fused(plan).linear(A, W, peel, F, *grp)
    # the CPU part is built first and entirely on the CPU stream (slice and transpose too): built
    # after the GPU part, or with its slice on the GPU stream, it waited for the GPU's command buffer
    # and the two ran one after the other (D48, 2048x4096x4096: 14.0 ms against 7.5; 2026-12-04)
    with mx.stream(mx.cpu):
        yc = A[:mc] @ W.T
    Ag = A[mc:]
    if callable(F):                   # sibling layers' shared left factors, formed after the CPU part
        F = F(Ag)
    yg = Ag @ W.T if plan == "C" else fused(plan).linear(Ag, W, False, F, *grp)
    return mx.concatenate([yc, yg], axis=0)


def _linear_call(self, x):
    if not STATE["on"] or id(self) in STATE["skip"] or "bias" in self:
        return _orig_linear_call(self, x)
    shp = x.shape
    A = x.reshape(-1, shp[-1])
    W = self.weight
    (M, K), N = A.shape, W.shape[0]
    mc = 0
    if STATE["force"]:
        f, grp = STATE["f"], (1, 1)
    else:
        pick = STATE["use"].get((STATE["arm"], M, K, N))
        f, grp, mc = (None if pick[0] == "C" else fused(pick[0]), pick[1], pick[2]) if pick else (None, None, 0)
    if mc:
        STATE["calls"][0] += 1
        F = None
        if f is not None and grp == (1, 1):
            sh = STATE["shared"]
            if sh is not None and sh[0] is x and sh[1] == (f.plan, False, mc):
                F = sh[2]
            else:
                def F(Ag, f=f, x=x, mc=mc):
                    Fl = f.left(Ag, False)
                    STATE["shared"] = (x, (f.plan, False, mc), Fl)
                    return Fl
        C = split_linear(A, W, "C" if f is None else f.plan, False, grp, mc, F)
        if STATE["eval"]:
            mx.eval(C)
        elif STATE["aeval"]:
            mx.async_eval(C)
        return C.reshape(*shp[:-1], N)
    if grp is None or M < 2 * f.m:
        STATE["calls"][1] += 1
        return _orig_linear_call(self, x)
    STATE["calls"][0] += 1
    peel = STATE["peel"] and STATE["peel_now"]
    # rows, like K and N, are padded inside the kernels when the plan's grid does not divide them
    # (measured 2026-12-04, R336/R363 at 8192 rows: padding blocks to 32 rows is 2% faster than the
    # scheme on M - M % 3 rows plus MLX on the rest, whose concatenation copies C)
    Af = A
    if grp == (1, 1):
        sh = STATE["shared"]
        if sh is not None and sh[0] is x and sh[1] == (f.plan, peel, 0):
            F = sh[2]
        else:
            F = f.left(Af, peel)
            STATE["shared"] = (x, (f.plan, peel, 0), F)    # keeps x alive, so its id is not reused
        C = f.linear(Af, W, peel, F)
    else:
        C = f.linear(Af, W, peel, None, *grp)
    if STATE["eval"]:
        mx.eval(C)
    elif STATE["aeval"]:
        mx.async_eval(C)
    return C.reshape(*shp[:-1], N)


nn.Linear.__call__ = _linear_call

# 4-bit (quantized) models: mlx-lm's QuantizedLinear.  Only "+cpu" applies (the fused schemes need BF16
# weights).  MLX's CPU kernels for packed weights are far too slow (quantized_matmul 3.3 GFLOP/s, dequantize
# 25 ms for 4096x4096), so the GPU unpacks the layer's weights to BF16, the unpacked copy is evaluated
# (otherwise the CPU part waited on the GPU's command buffer and the parts often ran one after the other),
# then the CPU multiplies its rows by it while the GPU runs its own 4-bit product on the others.
QSPEC = {}                          # group_size, bits, mode of the model's quantized layers
_orig_qlinear_call = nn.QuantizedLinear.__call__


def split_qlinear(A, wq, sc, bi, mc, gs, bits, mode):
    qmm = lambda a: mx.quantized_matmul(a, wq, scales=sc, biases=bi, transpose=True, group_size=gs, bits=bits,
                                        mode=mode)
    if mc == 0:
        return qmm(A)
    Wd = mx.dequantize(wq, sc, bi, group_size=gs, bits=bits, mode=mode)
    mx.eval(Wd)
    with mx.stream(mx.cpu):
        yc = A[:mc] @ Wd.T
    return mx.concatenate([yc, qmm(A[mc:])], axis=0)


def _qlinear_call(self, x):
    if not STATE["on"] or id(self) in STATE["skip"] or "bias" in self:
        return _orig_qlinear_call(self, x)
    shp = x.shape
    A = x.reshape(-1, shp[-1])
    (M, K), N = A.shape, self["weight"].shape[0]
    pick = STATE["use"].get((STATE["arm"], M, K, N))
    if not pick or not pick[2]:
        STATE["calls"][1] += 1
        return _orig_qlinear_call(self, x)
    STATE["calls"][0] += 1
    C = split_qlinear(A, self["weight"], self["scales"], self.get("biases"), pick[2], self.group_size, self.bits,
                      self.mode)
    # always evaluated: in one lazy graph every layer's unpacked BF16 copy stays alive to the end of the step
    # (Qwen3-8B 4-bit, C+cpu lazy: +12.8-13.2 GB peak; with the evaluation -0.36 to +0.05 GB; 2026-12-05)
    mx.eval(C)
    return C.reshape(*shp[:-1], N)


nn.QuantizedLinear.__call__ = _qlinear_call


class Peeling:
    """the model as mlx-lm sees it; marks the first prefill step (cache offset 0), where DropSW peels"""

    def __init__(self, model):
        self._m = model

    def __call__(self, inputs, cache=None, **kw):
        STATE["peel_now"] = cache is None or cache[0].offset == 0
        STATE["shared"] = None
        out = self._m(inputs, cache=cache, **kw)
        STATE["shared"] = None
        return out

    def __getattr__(self, name):
        return getattr(self._m, name)


def timeit(fn, reps):
    mx.eval(fn())
    mx.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def gate():
    """FP32 exactness of the Linear path (with and without peeling, odd row counts), and the
    BF16 error against lowperr's ratios"""
    rng = np.random.default_rng(5)
    print("# FP32: relative error of the patched Linear against FP64 (~1e-6 expected)")
    for arm in ["W", "W/W+peel", "SWd/SWd+peel", "D48", "D48+peel", "D48/SWd+peel", "R336+peel", "R363+peel",
                "R633+peel", "R336/W+peel"]:
        set_arm(arm)
        STATE["force"], STATE["peel_now"] = True, True
        for M in (512, 515):
            lin = nn.Linear(1024, 768, bias=False)
            lin.weight = mx.array(rng.standard_normal((768, 1024)).astype(np.float32))
            a = rng.standard_normal((M, 1024)).astype(np.float32)
            a[0] *= 2000
            ref = a.astype(np.float64) @ np.array(lin.weight).astype(np.float64).T
            c = np.array(lin(mx.array(a))).astype(np.float64)
            e1 = np.linalg.norm(c[1:] - ref[1:]) / np.linalg.norm(ref[1:])
            print(f"{arm:13s} M={M} {np.linalg.norm(c - ref) / np.linalg.norm(ref):.2e} rows 1.. {e1:.2e}")
    print("# FP32: products in groups (Fused.linear mg x ng), M = 512 and 504, row 0 x2000, peeled")
    for plan in ["W", "W/W", "D48", "D48/SWd", "R336", "R633"]:
        f = fused(plan)
        for M in (512, 504):
            a = rng.standard_normal((M, 1024)).astype(np.float32)
            a[0] *= 2000
            w = rng.standard_normal((768, 1024)).astype(np.float32)
            ref = a.astype(np.float64) @ w.astype(np.float64).T
            for gr in [(2, 1), (8, 1), (2, 2), (4, 4), (8, 4)]:
                c = np.array(f.linear(mx.array(a), mx.array(w), True, None, *gr)).astype(np.float64)
                e1 = np.linalg.norm(c[1:] - ref[1:]) / np.linalg.norm(ref[1:])
                print(f"{plan:8s} M={M} {gr[0]}x{gr[1]} {np.linalg.norm(c - ref) / np.linalg.norm(ref):.2e} "
                      f"rows 1.. {e1:.2e}")
    STATE["force"] = False
    set_arm("C")


def peak_extra(fn):
    """peak memory of one call above the memory live before it (MB), allocator cache emptied"""
    mx.synchronize()
    mx.clear_cache()
    mx.reset_peak_memory()
    base = mx.get_active_memory()
    y = fn()
    mx.eval(y)
    pk = mx.get_peak_memory() - base
    del y
    return pk / 1e6


def tune(arms, ms, kns, reps, rounds, out=print):
    """per arm and shape: MLX's A W^T against the fused product (with peeling when the arm peels)
    in each grouping of GROUPS (only (1, 1) for arms without a budget), and for "+cpu" arms each
    split of CPU_FRACS of the rows onto the CPU stream; the arm uses the fastest candidate whose extra
    peak over MLX's call is within its budget, where it is at least 1% faster than MLX.
    use[(arm, M, K, N)] = (plan, (mg, ng), mc) or None"""
    use = {}
    pk = {}
    arms = [a for a in arms if a != "C"]
    cpu = any("cpu" in arm_flags(a) for a in arms)
    keys = sorted({(plan, parse_arm(a)[1]) for a in arms for plan in arm_plans(a) if plan != "C"})
    if cpu:                           # the GPU part of a split is never peeled
        keys = sorted(set(keys) | {("C", False)} | {(plan, False) for a in arms if "cpu" in arm_flags(a)
                                                    for plan in arm_plans(a) if plan != "C"})
    grps = GROUPS if any(parse_arm(a)[2] is not None for a in arms) else [(1, 1)]
    errs = any(arm_err(a) is not None for a in arms)
    for M in ms:
        mcs = [0] + (sorted({int(round(M * fr / 32)) * 32 for fr in CPU_FRACS} - {0}) if cpu else [])
        for K, N in kns:
            A = (mx.random.normal((M, K)) * 1.0).astype(mx.bfloat16)
            W = (mx.random.normal((N, K)) / np.sqrt(K)).astype(mx.bfloat16)
            mx.eval(A, W)
            if QSPEC:                     # a 4-bit model: MLX's 4-bit product, split or not
                q = mx.quantize(W, group_size=QSPEC["gs"], bits=QSPEC["bits"], mode=QSPEC["mode"])
                wq, sc, bi = q[0], q[1], (q[2] if len(q) > 2 else None)
                mx.eval(wq, sc, *([bi] if bi is not None else []))
                W = None
            cands = [("C", None, None, 0)]
            for plan, peel in (keys if not QSPEC else [("C", False)]):
                for mc in mcs:
                    if plan == "C" and mc == 0:
                        continue
                    if mc and peel:           # row 0 is in the CPU part: the GPU part is never peeled
                        continue
                    for gr in (grps if plan != "C" else [(1, 1)]):
                        cands.append((plan, peel, gr, mc))

            def fn(c):
                plan, peel, gr, mc = c
                if QSPEC:
                    return lambda: split_qlinear(A, wq, sc, bi, mc, QSPEC["gs"], QSPEC["bits"], QSPEC["mode"])
                if plan == "C" and mc == 0:
                    return lambda: A @ W.T
                return lambda: split_linear(A, W, plan, peel, gr, mc)
            ts = {c: [] for c in cands}
            for c in cands:
                pk[c] = peak_extra(fn(c))
            er = {}
            if errs:                      # BF16 error over MLX's own, against the FP32 product
                Wr = W if not QSPEC else mx.dequantize(wq, sc, bi, group_size=QSPEC["gs"], bits=QSPEC["bits"],
                                                       mode=QSPEC["mode"])
                ref = A.astype(mx.float32) @ Wr.astype(mx.float32).T
                rel = lambda y: float(mx.sqrt(mx.sum((y.astype(mx.float32) - ref) ** 2) / mx.sum(ref ** 2)))
                ec = rel(fn(cands[0])())
                for c in cands[1:]:
                    if c[:2] + (c[3],) not in er:
                        er[c[:2] + (c[3],)] = rel(fn(c)()) / ec
                        out(f"tuneerr {c[0]}{'+peel' if c[1] else ''} {M} {K} {N} {er[c[:2] + (c[3],)]:.2f} {c[3]}")
                del ref
            for rd in range(rounds + 1):
                for c in cands:
                    t = timeit(fn(c), reps)
                    if rd:
                        ts[c].append(t)
            tc = float(np.median(ts[cands[0]]))
            pc = pk[cands[0]]
            tm = {c: float(np.median(ts[c])) for c in cands[1:]}
            for c in cands[1:]:
                out(f"tunegrp {c[0]}{'+peel' if c[1] else ''} {M} {K} {N} {c[2][0]}x{c[2][1]} {tc * 1e3:.3f} "
                    f"{tm[c] * 1e3:.3f} {tc / tm[c]:.3f} {pk[c] - pc:.0f} {c[3]}")
            for a in arms:
                _, peel, bud = parse_arm(a)
                emax = arm_err(a)
                acpu = "cpu" in arm_flags(a)
                ok = [c for c in tm if (c[0] in arm_plans(a) or (acpu and c[0] == "C"))
                      and (c[1] == peel or c[3]) and (acpu or c[3] == 0) and tm[c] < 0.99 * tc
                      and (c[2] == (1, 1) if bud is None else pk[c] - pc <= bud)
                      and (emax is None or er[c[:2] + (c[3],)] <= emax)]
                best = min(ok, key=lambda c: tm[c]) if ok else None
                use[(a, M, K, N)] = (best[0], best[2], best[3]) if best else None
                if best:
                    out(f"tune {a} {M} {K} {N} {tc * 1e3:.3f} {tm[best] * 1e3:.3f} {tc / tm[best]:.3f} 1 "
                        f"{best[2][0]}x{best[2][1]} {pk[best] - pc:.0f} {best[0]} {best[3]}")
                else:
                    out(f"tune {a} {M} {K} {N} {tc * 1e3:.3f} - - 0 - - - 0")
    return use


def model_kns(model):
    kns = set()
    for _, m in model.named_modules():
        if isinstance(m, nn.Linear) and id(m) not in STATE["skip"]:
            kns.add((m.weight.shape[1], m.weight.shape[0]))
        elif isinstance(m, nn.QuantizedLinear) and id(m) not in STATE["skip"]:
            QSPEC.update(gs=m.group_size, bits=m.bits, mode=m.mode)
            kns.add((m["scales"].shape[1] * m.group_size, m["weight"].shape[0]))
    return sorted(kns)


def load_model(model_dir):
    from mlx_lm import load
    model, tok = load(model_dir)
    if "lm_head" in model:
        STATE["skip"].add(id(model["lm_head"]))
    return model, tok


def wikitext_ids(tok, parquet):
    import pyarrow.parquet as pq
    return tok.encode("\n\n".join(pq.read_table(parquet).column("text").to_pylist()))


def ttft(model_dir, parquet, arms, lens, rounds, reps_tune, tune_rounds=2, minutes=0):
    """minutes > 0 (command power): per length and arm, prefills back to back for that many published minutes of
    the measured system power (energy/ioenergy.py minutes) in place of the timed rounds"""
    from mlx_lm.generate import generate_step
    model, tok = load_model(model_dir)
    ids = wikitext_ids(tok, parquet)
    kns = model_kns(model)
    steps = {S: (S if S <= 8192 else 4096) for S in lens}
    ms = sorted(set(steps.values()))
    plans = [a for a in arms if a != "C"]
    print(f"# mlx_prefill ttft {model_dir} mlx {mx.__version__} {time.ctime()}")
    print(f"# linear shapes (K, N): {kns}; prefill steps {steps}")
    print("# tunegrp plan M K N mgxng mlx_ms fused_ms speedup extra_peak_MB cpu_rows")
    print("# tune arm M K N mlx_ms fused_ms speedup used mgxng extra_peak_MB plan cpu_rows")
    print("# tuneerr plan M K N bf16_error_over_mlx cpu_rows")
    STATE["use"] = tune(plans, ms, kns, reps_tune, tune_rounds, lambda s: print(s, flush=True))
    wrapped = Peeling(model)
    print("# ttft S arm round ms peak_GB first_token fused_calls native_calls")
    try:                            # component joules of the timed window (energy/ioenergy.c), if the library is built
        sys.path.insert(0, os.path.join(HERE, "..", "..", "energy"))
        from ioenergy import Meter
        meter = Meter()
        print("# ttftJ S arm round joules watts " + " ".join(f"{c}_J" for c in Meter.SHORT))
    except (ImportError, OSError):
        meter = None
    off = 1000                      # start inside the text, away from the file's opening
    cpeak = {}                      # the unmodified model's peak per length (GB), for "@" limits
    default_limit = mx.set_memory_limit(1 << 62)
    mx.set_memory_limit(default_limit)
    assert not any("@" in a for a in arms) or arms[0] == "C", "@ limits need C first"
    if minutes:
        from ioenergy import minutes as run_minutes
        print("# power S arm system_W component_W s_per_prefill ms_per_token system_mJ_per_token "
              "component_mJ_per_token prefills W_of_each_minute | " + " ".join(f"{c}_W" for c in Meter.SHORT))
        for S in lens:
            prompt = mx.array(ids[off:off + S + 1])
            for arm in arms:
                set_arm(arm)

                def work():
                    mx.clear_cache()
                    next(generate_step(prompt, wrapped, max_tokens=1, prefill_step_size=steps[S]))
                    mx.synchronize()
                work()
                sw, per, cw, calls = run_minutes(meter, work, minutes)
                s = sum(calls) / len(calls)
                print(f"power {S} {arm} {sw:.2f} {cw.sum():.2f} {s:.3f} {s / S * 1e3:.3f} {sw * s / S * 1e3:.1f} "
                      f"{cw.sum() * s / S * 1e3:.1f} {len(calls)} " + ",".join(f"{w:.2f}" for w in per) + " | "
                      + " ".join(f"{x:.2f}" for x in cw), flush=True)
        set_arm("C")
        print("# MLXPREFILL_DONE", flush=True)
        return
    for rd in range(rounds + 1):    # round 0 warms up (kernels, clocks) and is not kept
        for S in lens:
            # S + 1 tokens: generate_step prefills all but the last in steps, so the step is S rows
            prompt = mx.array(ids[off:off + S + 1])
            for arm in arms:
                set_arm(arm)
                lim = arm_limit(arm)
                if lim is not None:
                    mx.set_memory_limit(int((cpeak[S] + lim) * 1e9))
                STATE["calls"] = [0, 0]
                mx.clear_cache()
                mx.reset_peak_memory()
                e0 = meter.read() if meter else None
                t0 = time.perf_counter()
                # generate_step yields y.item(), which waits for the GPU, so the time is complete
                y, _ = next(generate_step(prompt, wrapped, max_tokens=1, prefill_step_size=steps[S]))
                t = time.perf_counter() - t0
                if meter:
                    e = meter.read() - e0
                    print(f"ttftJ {S} {arm} {rd} {e.sum():.2f} {e.sum() / t:.2f} " + " ".join(f"{x:.2f}" for x in e))
                # generate_step queued its next decode step before yielding; finish it outside the
                # timed window so it does not run inside the next arm's time
                mx.synchronize()
                if arm == "C":
                    cpeak[S] = mx.get_peak_memory() / 1e9
                if lim is not None:
                    mx.set_memory_limit(default_limit)
                print(f"ttft {S} {arm} {rd} {t * 1e3:.1f} {mx.get_peak_memory() / 1e9:.2f} {int(y)} "
                      f"{STATE['calls'][0]} {STATE['calls'][1]}", flush=True)
    set_arm("C")
    print("# MLXPREFILL_DONE", flush=True)


def ppl(model_dir, parquet, arms, nchunks, L):
    model, tok = load_model(model_dir)
    ids = wikitext_ids(tok, parquet)
    nchunks = min(nchunks, len(ids) // L)
    wrapped = Peeling(model)
    autos = [a for a in arms if parse_arm(a)[0] == "auto" or "cpu" in arm_flags(a)]
    if autos:                       # the planner's picks for the chunk's shapes
        print("# tune arm M K N mlx_ms fused_ms speedup used mgxng extra_peak_MB plan")
        STATE["use"] = tune(autos, [L], model_kns(model), 7, 1, lambda s: print(s, flush=True))
    print(f"# mlx_prefill ppl {model_dir} chunks {nchunks} x {L} arms {arms} (fused Metal path, every layer)")
    print("# chunk arm nll_sum ntok agree_top1 kl_mean nonfinite secs", flush=True)
    for ci in range(nchunks):
        x = mx.array(ids[ci * L:(ci + 1) * L])[None]
        tgt = x[0, 1:]
        set_arm("C")
        lp0 = nn.log_softmax(wrapped(x)[0].astype(mx.float32), axis=-1)
        top0 = mx.argmax(lp0, axis=-1)
        p0 = mx.exp(lp0)
        mx.eval(lp0, top0, p0)
        for arm in arms:
            t0 = time.time()
            if arm == "C":
                lp = lp0
            else:
                set_arm(arm)
                STATE["force"] = arm not in autos
                lp = nn.log_softmax(wrapped(x)[0].astype(mx.float32), axis=-1)
            nll = -mx.take_along_axis(lp[:-1], tgt[:, None], axis=-1).sum()
            agree = (mx.argmax(lp, axis=-1) == top0).astype(mx.float32).mean()
            kl = (p0 * (lp0 - lp)).sum(axis=-1).mean()
            nonfinite = (~mx.isfinite(lp)).sum()
            mx.eval(nll, agree, kl, nonfinite)
            print(f"{ci} {arm} {nll.item():.6f} {L - 1} {agree.item():.6f} {kl.item():.6e} {nonfinite.item()} "
                  f"{time.time() - t0:.2f}", flush=True)
    set_arm("C")
    print("# MLXPPL_DONE", flush=True)


def gencheck(model_dir, parquet, arms, lens, nprompts, ngen, reps_tune):
    """generation after a prefill: per prompt, the unmodified model (C) prefills it and generates ngen tokens
    greedily; every other arm prefills the same prompt (its kernels; decode steps of one row stay MLX's own)
    and is fed C's tokens one at a time (teacher forcing, so one disagreement does not change the rest);
    per step the KL divergence of the arm's next-token distribution from C's and whether the top tokens agree"""
    from mlx_lm.models.cache import make_prompt_cache
    model, tok = load_model(model_dir)
    ids = wikitext_ids(tok, parquet)
    kns = model_kns(model)
    arms = [a for a in arms if a != "C"]
    print(f"# mlx_prefill gencheck {model_dir} mlx {mx.__version__} {time.ctime()} arms {arms} lens {lens} "
          f"prompts {nprompts} gen {ngen}")
    STATE["use"] = tune(arms, sorted(set(lens)), kns, reps_tune, 2, lambda s: print(s, flush=True))
    wrapped = Peeling(model)
    print("# genstep S prompt arm step kl top1_agree")
    print("# gen S prompt arm mean_kl max_kl top1_agree first_disagreement_step(0=none) prefill_s decode_s", flush=True)
    stride = max(1, (len(ids) - 1000 - max(lens) - 1) // max(1, nprompts))
    for S in lens:
        for pi in range(nprompts):
            prompt = mx.array(ids[1000 + pi * stride:1000 + pi * stride + S])
            set_arm("C")
            cache = make_prompt_cache(model)
            t0 = time.perf_counter()
            logits = wrapped(prompt[None], cache=cache)[0, -1]
            lps = [nn.log_softmax(logits.astype(mx.float32))]
            mx.eval(lps[0])
            t1 = time.perf_counter()
            toks = []
            for _ in range(ngen):
                y = mx.argmax(lps[-1])
                toks.append(y)
                logits = wrapped(y.reshape(1, 1), cache=cache)[0, -1]
                lps.append(nn.log_softmax(logits.astype(mx.float32)))
                mx.eval(lps[-1])
            t2 = time.perf_counter()
            print(f"gen {S} {pi} C 0 0 1 0 {t1 - t0:.2f} {t2 - t1:.2f}", flush=True)
            for arm in arms:
                set_arm(arm)
                STATE["calls"] = [0, 0]
                cache = make_prompt_cache(model)
                t0 = time.perf_counter()
                logits = wrapped(prompt[None], cache=cache)[0, -1]
                kls, agree = [], []
                for step in range(ngen + 1):
                    lp = nn.log_softmax(logits.astype(mx.float32))
                    kl = (mx.exp(lps[step]) * (lps[step] - lp)).sum()
                    ag = mx.argmax(lp) == mx.argmax(lps[step])
                    mx.eval(kl, ag)
                    kls.append(kl.item())
                    agree.append(bool(ag.item()))
                    print(f"genstep {S} {pi} {arm} {step} {kls[-1]:.4e} {int(agree[-1])}")
                    if step == 0:
                        t1 = time.perf_counter()
                    if step < ngen:
                        logits = wrapped(toks[step].reshape(1, 1), cache=cache)[0, -1]
                t2 = time.perf_counter()
                first = next((i + 1 for i, a in enumerate(agree) if not a), 0)
                print(f"gen {S} {pi} {arm} {np.mean(kls):.4e} {max(kls):.4e} {np.mean(agree):.4f} {first} "
                      f"{t1 - t0:.2f} {t2 - t1:.2f} calls {STATE['calls'][0]} {STATE['calls'][1]}", flush=True)
    set_arm("C")
    print("# GENCHECK_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gate", "tune", "ttft", "power", "ppl", "gencheck"])
    ap.add_argument("--minutes", type=int, default=3)
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--arms", default="C,W+peel,W/W+peel,SWd/SWd+peel,D48+peel,D48/SWd+peel")
    ap.add_argument("--plans", default="W+peel,W/W+peel,SWd/SWd+peel,D48+peel,D48/SWd+peel")
    ap.add_argument("--ms", default="2048,4096,8192")
    ap.add_argument("--model-shapes", default="4096x4096,4096x1024,4096x12288,12288x4096")
    ap.add_argument("--lens", default="2048,4096,8192,16384")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--auto", default=",".join(AUTO), help="the planner's candidate plans")
    ap.add_argument("--tune-rounds", type=int, default=2)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--gen", type=int, default=200)
    a = ap.parse_args()
    AUTO[:] = a.auto.split(",")
    if a.cmd == "gate":
        gate()
    elif a.cmd == "tune":
        kns = [tuple(map(int, s.split("x"))) for s in a.model_shapes.split(",")]
        print("# tunegrp plan M K N mgxng mlx_ms fused_ms speedup extra_peak_MB cpu_rows")
        print("# tune arm M K N mlx_ms fused_ms speedup used mgxng extra_peak_MB plan cpu_rows")
        tune(a.plans.split(","), [int(m) for m in a.ms.split(",")], kns, a.reps, a.tune_rounds,
             lambda s: print(s, flush=True))
    elif a.cmd in ("ttft", "power"):
        ttft(a.paths[0], a.paths[1], a.arms.split(","), [int(s) for s in a.lens.split(",")], a.rounds, a.reps,
             a.tune_rounds, a.minutes if a.cmd == "power" else 0)
    elif a.cmd == "gencheck":
        gencheck(a.paths[0], a.paths[1], a.arms.split(","), [int(s) for s in a.lens.split(",")], a.prompts, a.gen,
                 a.reps)
    else:
        ppl(a.paths[0], a.paths[1], a.arms.split(","), a.chunks, a.len)


if __name__ == "__main__":
    main()
