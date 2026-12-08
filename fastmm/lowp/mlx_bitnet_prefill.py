#!/usr/bin/env python3
"""Whole-model prefill of BitNet b1.58 2B (microsoft/bitnet-b1.58-2B-4T) on Apple's GPU, with the products of
the ternary layers replaced.

mlx-lm runs every BitLinear layer with one Metal kernel on the packed 2-bit weights (1.07 TFLOP/s at prefill,
mlx_exact.py bench).  This program loads the model through mlx-lm, then swaps the 210 ternary layers
(30 x q, k, v, o, gate, up, down) for other products and times the prefill of T tokens: the 30 layers and the
logits of the last token.  Token ids are random (no tokenizer is needed; the time does not depend on them).

Arms (y is a layer's output, W its ternary weights N x K, s_w its weight scale):
  mlx-lm          unchanged: y = (x W^T) s_w by mlx-lm's kernel, FP32 sums, one rounding to BF16
  dense           W s_w stored in BF16 (entries -s_w, 0, +s_w: 2 bytes a weight), y = MLX's BF16 GEMM
  dense-i8        W stored in int8 (1 byte a weight), converted to BF16 in every call, y = GEMM, then times s_w
  unpack          the packed weights as mlx-lm stores them (2 bits a weight, nothing else kept): one Metal pass
                  per call writes W s_w in BF16, then MLX's BF16 GEMM; the output is bit for bit that of dense
  hybridR         mlx-lm's kernel when a call has fewer than R rows (decode), unpack from R rows up (prefill)
  act8+dense      the trained model's 8-bit activations (mlx-lm leaves this step out): per token
                  x_q = clip(round(127 x / max|x|), -128, 127), y = (x_q W^T) (s_w max|x| / 127); the product
                  of integers by MLX's BF16 GEMM (the exact integer result, rounded once to BF16)
  act8+PLAN       the same with the exact integer scheme PLAN of mlx_exact.py (FP16 factors, steel GEMM, BF16
                  output) where both sides of W are multiples of 256 (not k, v: 640 outputs, dense there).
                  PLAN is used where its worst-case bound covers K; elsewhere (D48 at K = 6912) when the
                  call's certificate holds (largest absolute row sum of x_q), else S/S, which is proved.
                  The output of every layer is bit for bit that of act8+dense.
  act8+PLAN+rc    the same with the right factors of the weights computed once and kept (FP16, 6 bytes a
                  weight for D48) in place of one pass over W per call

  mlx_bitnet_prefill.py check [--tokens 512] [--arms ...]
        logits of all positions against the first arm: largest and mean difference, top-1 agreement, mean KL;
        act8 arms also bit for bit against act8+dense; the unpacked weights against a file of
        bitnet_unpack.py (--i8 FILE)
  mlx_bitnet_prefill.py bench [--tokens 512,1024,2048,4096] [--rounds 5] [--arms ...]
        time of one prefill per arm, interleaved; least and largest of the rounds
  mlx_bitnet_prefill.py decode [--context 512] [--steps 33] [--rounds 5] [--arms ...]
        time of one generation step (one token through the model with mlx-lm's KV cache after a prefill of
        --context tokens, logits evaluated), per arm, interleaved
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import mlx.core as mx  # noqa: E402

import mlx_exact as mxe  # noqa: E402

mxe.mx = mx
BF, F32 = mx.bfloat16, mx.float32
PROJ = [("self_attn", n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")] + \
       [("mlp", n) for n in ("gate_proj", "up_proj", "down_proj")]


@mx.compile
def quant8(x):
    """per row: 127 / max|x| (the trained model's activation step); the integers in BF16 and max|x| / 127"""
    xf = x.astype(F32)
    s = 127.0 / mx.maximum(mx.max(mx.abs(xf), axis=-1, keepdims=True), 1e-5)
    return mx.clip(mx.round(xf * s), -128.0, 127.0).astype(BF), 1.0 / s


@mx.compile
def unscale(c, r):
    """the integer product (BF16) times the row's scale, in one pass"""
    return (c * r).astype(BF)


@mx.compile
def rowsum(a):
    """the largest absolute row sum (exact in FP32: at most 128 K)"""
    return mx.max(mx.sum(mx.abs(a.astype(F32)), axis=-1))


_unpack = None


def unpack_bf(packed, scale):
    """packed ternary weights (uint8 [N/4, K], field i of a byte = row i N/4 + r) -> W s_w in BF16 [N, K]"""
    global _unpack
    if _unpack is None:
        _unpack = mx.fast.metal_kernel(name="ternary_unpack", input_names=["P", "S"], output_names=["W"], source="""
            uint c = thread_position_in_grid.x, r = thread_position_in_grid.y;
            if (c >= K || r >= R) return;
            uint w = P[r * K + c];
            float s = float(S[0]);
            for (uint i = 0; i < 4; i++)
                W[(i * R + r) * K + c] = static_cast<T>(float(int((w >> (2 * i)) & 3u) - 1) * s);
        """)
    R, K = packed.shape
    return _unpack(inputs=[packed, scale], template=[("T", BF), ("R", R), ("K", K)], grid=(K, R, 1),
                   threadgroup=(min(512, K), 1, 1), output_shapes=[(4 * R, K)], output_dtypes=[BF])[0]


class Store:
    """the model's ternary layers: the modules of mlx-lm, and the weights unpacked to int8"""

    def __init__(self, model):
        self.model, self.orig, self.w8, self.scale, self._bf = model, {}, {}, {}, {}
        top = []
        for l, layer in enumerate(model.layers):
            for grp, nm in PROJ:
                m = getattr(getattr(layer, grp), nm)
                assert m.bias is None and not m.invert_weight_scales
                f = mx.concatenate([(m.weight >> (2 * i)) & 3 for i in range(4)], axis=0)   # field i: rows i N/4 ...
                key = (l, grp, nm)
                self.orig[key], self.w8[key], self.scale[key] = m, f.astype(mx.int8) - 1, m.weight_scale
                top.append(mx.max(f))
        mx.eval(list(self.w8.values()))
        assert max(t.item() for t in top) <= 2, "field value 3: wrong layout"
        self.keys = list(self.orig)
        self.count = sum(w.size for w in self.w8.values())

    def bf(self, key, folded):
        """the weights in BF16: ternary, or times the weight scale"""
        if (key, folded) not in self._bf:
            w = self.w8[key].astype(BF)
            self._bf[key, folded] = w * self.scale[key] if folded else w
        return self._bf[key, folded]

    def install(self, arm):
        for (l, grp, nm), f in arm.layers.items():
            setattr(getattr(self.model.layers[l], grp), nm, f)


class Arm:
    def __init__(self, name, st):
        self.name, self.st = name, st
        self.act8 = name.startswith("act8+")
        body = name[5:] if self.act8 else name
        self.rc = body.endswith("+rc")
        self.kind = body[:-3] if self.rc else body
        self.thr = 0
        if not self.act8 and (self.kind == "unpack" or self.kind.startswith("hybrid")):
            self.kind, self.thr = "unpack", int(self.kind[6:] or 0)
        assert self.act8 or self.kind in ("mlx-lm", "dense", "dense-i8", "unpack"), name
        self.plans, self.bytes, self.keep = {}, 0, []
        self.reset()
        self.calls = self.fallbacks = 0
        self.smax = 0.0
        self.layers = {key: self.make(key) for key in st.keys}
        mx.eval(self.keep)
        self.keep = None

    def reset(self):
        self._qin, self._q, self._fl = None, None, {}

    def plan(self, name):
        if name not in self.plans:
            self.plans[name] = mxe.Plan(name, mx.float16)
        return self.plans[name]

    def quant(self, x):
        if self._qin is not x:                     # q, k, v (and gate, up) read the same activations
            xq, inv = quant8(x.reshape(-1, x.shape[-1]))
            self._qin, self._q = x, (xq, inv)
        return self._q

    def left(self, p, a):
        if p.plan not in self._fl or self._fl[p.plan][0] is not a:      # gate and up share the left factors
            self._fl[p.plan] = (a, p.left(a))
        return self._fl[p.plan][1]

    def make(self, key):
        st = self.st
        w8, sc = st.w8[key], st.scale[key]
        N, K = w8.shape
        if self.kind == "mlx-lm":
            self.bytes += st.orig[key].weight.nbytes
            return st.orig[key]
        if self.kind == "unpack":
            orig, thr = st.orig[key], self.thr
            self.bytes += orig.weight.nbytes

            def g(x):
                if x.size // K < thr:
                    return orig(x)
                return mx.matmul(x, unpack_bf(orig.weight, sc).T)
            return g
        if self.kind == "dense" and not self.act8:
            wf = st.bf(key, True)
            self.keep.append(wf)
            self.bytes += wf.nbytes
            return lambda x: mx.matmul(x, wf.T)
        if self.kind == "dense-i8":
            self.bytes += w8.nbytes
            return lambda x: mx.matmul(x, w8.astype(BF).T) * sc
        prod = self.product(key)
        scf = sc.astype(F32)

        def f(x):
            xq, inv = self.quant(x)
            return unscale(prod(xq), inv * scf).reshape(*x.shape[:-1], N)
        return f

    def product(self, key):
        """x_q (M x K, integers in BF16) -> x_q W^T in BF16"""
        st = self.st
        w8 = st.w8[key]
        N, K = w8.shape
        if self.kind == "dense" or N % 256 or K % 256:
            wt = st.bf(key, False)
            self.keep.append(wt)
            self.bytes += wt.nbytes
            return lambda a: mx.matmul(a, wt.T)
        p = self.plan(self.kind)
        assert p.fits(), f"{self.kind}: the factors do not fit FP16"
        proved = p.kmax() >= K
        fb = None if proved else self.plan("S/S")
        assert proved or (fb.kmax() >= K and fb.fits())
        fr = p.right_t(w8) if self.rc else None
        self.bytes += w8.nbytes + (fr.nbytes if self.rc else 0)
        if self.rc:
            self.keep.append(fr)

        def f(a):
            q = p
            self.calls += 1
            if not proved:
                s = rowsum(a).item()
                self.smax = max(self.smax, s)
                if not p.certificate(s):
                    q = fb
                    self.fallbacks += 1
            FR = fr if (fr is not None and q is p) else q.right_t(w8)
            return q.post(q.products(self.left(q, a), FR), a.shape[0], N, BF)
        return f


def prefill(model, toks):
    """the 30 layers on all tokens, and the logits of the last token"""
    return model.model.embed_tokens.as_linear(model.model(toks)[:, -1:, :])


def load(a):
    from mlx_lm.utils import load_model
    t = time.perf_counter()
    model, cfg = load_model(Path(a.model))
    st = Store(model)
    print(f"# model {a.model} layers {len(model.layers)} ternary matrices {len(st.keys)} weights {st.count / 1e9:.3f}e9 "
          f"load+unpack {time.perf_counter() - t:.1f} s", flush=True)
    arms = [Arm(n, st) for n in a.arms]
    for arm in arms:
        print(f"# arm {arm.name}: ternary weights stored in {arm.bytes / 2 ** 30:.2f} GB", flush=True)
    return model, cfg, st, arms


def tokens(cfg, T, seed):
    return mx.array(np.random.default_rng(seed).integers(0, min(cfg["vocab_size"], 128000), (1, T)))


def cmd_check(a):
    model, cfg, st, arms = load(a)
    if a.i8:
        l, nm = os.path.basename(a.i8).split("_")[0], "_".join(os.path.basename(a.i8).split("_")[1:3])
        key = next(k for k in st.keys if k[0] == int(l[1:]) and k[2] == nm)
        ref = np.fromfile(a.i8, dtype=np.int8).reshape(st.w8[key].shape)
        print(f"# unpack {key} against {a.i8}: {'equal' if np.array_equal(np.array(st.w8[key]), ref) else 'DIFFERENT'}")
    print("# check tokens arm max|dlogit| mean|dlogit| top1_agreement mean_KL_nats(first||arm) note")
    for T in a.tokens:
        toks = tokens(cfg, T, a.seed)
        out = {}
        for arm in arms:
            st.install(arm)
            arm.calls = arm.fallbacks = 0
            arm.smax = 0.0
            y = model(toks)[0].astype(F32)
            mx.eval(y)
            arm.reset()
            out[arm.name] = y
            ref = out[arms[0].name]
            lp, lq = ref - mx.logsumexp(ref, axis=-1, keepdims=True), y - mx.logsumexp(y, axis=-1, keepdims=True)
            d = mx.abs(y - ref)
            note = ""
            if arm.act8 and "act8+dense" in out:
                note = "bits_of_act8+dense:" + ("equal" if mx.array_equal(y, out["act8+dense"]).item() else "DIFFERENT")
            if arm.kind == "unpack" and "dense" in out:
                note = "bits_of_dense:" + ("equal" if mx.array_equal(y, out["dense"]).item() else "DIFFERENT")
            if arm.calls:
                note += f" scheme_calls:{arm.calls} largest_row_sum:{arm.smax:.0f} fallbacks_to_S/S:{arm.fallbacks}"
            print(f"check {T} {arm.name} {mx.max(d).item():.4f} {mx.mean(d).item():.5f} "
                  f"{mx.mean(mx.argmax(y, axis=-1) == mx.argmax(ref, axis=-1)).item():.4f} "
                  f"{mx.mean(mx.sum(mx.exp(lp) * (lp - lq), axis=-1)).item():.3e} {note}", flush=True)


def cmd_bench(a):
    model, cfg, st, arms = load(a)
    print("# bench tokens arm ms_least ms_largest tokens_per_s over_first_arm over_second_arm working_GB")
    for T in a.tokens:
        toks = tokens(cfg, T, a.seed)
        ts = {arm.name: [] for arm in arms}
        work = {}
        for rnd in range(a.rounds + 1):                      # round 0 compiles the kernels
            for arm in arms:
                st.install(arm)
                mx.synchronize()
                base = mx.get_active_memory()
                mx.reset_peak_memory()
                t = time.perf_counter()
                mx.eval(prefill(model, toks))
                mx.synchronize()
                dt = time.perf_counter() - t
                arm.reset()
                if rnd:
                    ts[arm.name].append(dt)
                    work[arm.name] = max(work.get(arm.name, 0), mx.get_peak_memory() - base)
        lo = {n: min(v) for n, v in ts.items()}
        for i, arm in enumerate(arms):
            n = arm.name
            print(f"bench {T} {n} {lo[n] * 1e3:.1f} {max(ts[n]) * 1e3:.1f} {T / lo[n]:.0f} "
                  f"{lo[arms[0].name] / lo[n]:.3f} {lo[arms[min(1, len(arms) - 1)].name] / lo[n]:.3f} "
                  f"{work[n] / 2 ** 30:.2f}", flush=True)


def cmd_decode(a):
    from mlx_lm.models.cache import make_prompt_cache
    model, cfg, st, arms = load(a)
    print("# decode context arm ms_per_token_least ms_per_token_largest tokens_per_s over_first_arm")
    try:                            # component joules of the least-time round (energy/ioenergy.c), if built
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "energy"))
        from ioenergy import Meter
        meter = Meter()
        print("# decodeJ context arm mJ_per_token watts " + " ".join(f"{c}_mJ" for c in Meter.SHORT))
    except (ImportError, OSError):
        meter = None
    for C in a.context:
        toks = tokens(cfg, C + a.steps, a.seed)
        fast = next((arm for arm in arms if arm.kind in ("dense", "unpack") and not arm.act8 and not arm.thr), arms[0])
        ts = {arm.name: [] for arm in arms}
        es = {}
        for rnd in range(a.rounds + 1):
            for arm in arms:
                cache = make_prompt_cache(model)
                st.install(fast)                    # the context's prefill is not timed: a fast arm does it
                mx.eval(model(toks[:, :C], cache=cache)[:, -1])
                st.install(arm)
                mx.eval(model(toks[:, C:C + 1], cache=cache))
                mx.synchronize()
                e0 = meter.read() if meter else None
                t = time.perf_counter()
                for i in range(1, a.steps):
                    mx.eval(model(toks[:, C + i:C + i + 1], cache=cache))
                mx.synchronize()
                dt = (time.perf_counter() - t) / (a.steps - 1)
                ej = (meter.read() - e0) / (a.steps - 1) if meter else None
                arm.reset()
                fast.reset()
                if rnd:
                    ts[arm.name].append(dt)
                    if meter and dt == min(ts[arm.name]):
                        es[arm.name] = ej
        lo = {n: min(v) for n, v in ts.items()}
        for arm in arms:
            n = arm.name
            print(f"decode {C} {n} {lo[n] * 1e3:.2f} {max(ts[n]) * 1e3:.2f} {1 / lo[n]:.1f} {lo[arms[0].name] / lo[n]:.3f}",
                  flush=True)
            if meter:
                print(f"decodeJ {C} {n} {es[n].sum() * 1e3:.1f} {es[n].sum() / lo[n]:.2f} "
                      + " ".join(f"{x * 1e3:.1f}" for x in es[n]), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "decode"])
    ap.add_argument("--model", default=os.path.expanduser("~/models/bitnet-b1.58-2B-4T"))
    ap.add_argument("--arms", type=lambda s: s.split(","),
                    default=["mlx-lm", "dense", "dense-i8", "act8+dense", "act8+D48", "act8+D48+rc"])
    ap.add_argument("--tokens", type=lambda s: [int(v) for v in s.split(",")], default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--context", type=lambda s: [int(v) for v in s.split(",")], default=[512])
    ap.add_argument("--steps", type=int, default=33)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--i8", default=None)
    a = ap.parse_args()
    a.tokens = a.tokens or ([512] if a.cmd == "check" else [512, 1024, 2048, 4096])
    print(f"# mlx_bitnet_prefill {' '.join(sys.argv[1:])} mlx {mx.__version__} {time.ctime()}", flush=True)
    {"check": cmd_check, "bench": cmd_bench, "decode": cmd_decode}[a.cmd](a)


if __name__ == "__main__":
    main()
