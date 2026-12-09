#!/usr/bin/env python3
"""One row times a packed ternary matrix on Apple's GPU: kernels for the generation step of BitNet b1.58.

A generation step sends one row x (1 x K, BF16) through every ternary layer: y = (x W^T) s_w, W in {-1, 0, +1}
(N x K), stored by mlx-lm in 2 bits a weight (uint8 [N/4, K]; field i of the byte at [r, c] is
W[i N/4 + r, c] + 1).  mlx-lm's kernel has 32 threads per packed row; a thread reads 4 adjacent columns every
128 and does one multiply-add per weight (the field to an integer, to FP32, times x).  The kernels here keep
that source (32 threads per packed row, FP32 sums, simd_sum, one rounding to BF16) and change one line:

  mlx-lm      mlx-lm's kernel, unchanged
  madC        mlx-lm's term from the generator here, C = 1 or 4 adjacent columns per thread and step (mad4: a
              control, mlx-lm's kernel again)
  sgnC        no multiply: the term is select(0, select(-x, x, field == 2), field != 1).  The terms and their
              order are mlx-lm's when C = 4, and the output is mlx-lm's bit for bit.
  selC        the sum of x f (f = W + 1) as two masked sums, minus the sum of x (other rounding)
  tabG        (G = 2, 4) a table per group of G columns: T[g, i] = the sum of x[c] W[c] over the group for
              every value i of its G fields (FP32, 4^G entries a group); an output is K/G table entries added
  +f          (after sgn4 and the like, decode and power) q, k, v, which read the same row, in one kernel
              call; gate and up in one
  +ff         also relu2(gate) * up in the gate, up call, with MLX's rounding to BF16 after every step

  mlx_ternrow.py check [--layers 0,14,29]
        every kernel on the model's weights against the exact product (float64 on the CPU): outputs that are
        not the correctly rounded BF16 value, and the largest difference in units of the last place
  mlx_ternrow.py bench [--rounds 4] [--secs 1]
        time and component joules of one call per matrix shape and kernel, and of the fused calls (30 layers'
        weights in one graph, interleaved); the cost of a call that reads one packed row
  mlx_ternrow.py split
        where a generation step of mlx-lm goes: the step with the ternary layers replaced by a copy of their
        input, without the output head, and without both
  mlx_ternrow.py decode [--arms mlx-lm,sgn4,sgn4+f,sgn4+ff] [--context 512] [--steps 129] [--rounds 5]
        time and component joules of a generation step per arm, interleaved; the logits of the timed steps
        against the first arm
  mlx_ternrow.py power [--arms ...] [--minutes 3]
        minutes of generation steps per arm: the measured power into the machine (energy/README.md) beside
        the component estimates.  The two can disagree between kernels: believe the measured one.
  mlx_ternrow.py patch [--tokens 1,4,64,512,2048] [--rounds 3]
        the same change in mlx-lm's own kernel (its four multiply lines replaced), which serves any number
        of rows: a forward of T tokens, time and bits against the original
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
BF, F32 = mx.bfloat16, mx.float32
_k = {}


def _kernel(name, inputs, outputs, source):
    """the kernel `name`, built at its first use from source() (the text is not rebuilt in later calls: that
    costs about 3 us a call)"""
    if name not in _k:
        _k[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=outputs, source=source())
    return _k[name]


def table(x, G):
    """x [1, K] -> T [K/G, 4^G] FP32: entry i of group g is the sum of x[G g + j] (f_j - 1), f_j = (i >> 2j) & 3"""
    K = x.shape[-1]
    E = 4 ** G
    k = _kernel(f"tern_table{G}", ["x"], ["T"], lambda: """
        uint i = thread_position_in_grid.x, g = thread_position_in_grid.y;
        float s = 0.0f;
        for (uint j = 0; j < G; j++)
            s += float(x[G * g + j]) * float(int((i >> (2 * j)) & 3u) - 1);
        T[g * E + i] = s;
    """)
    return k(inputs=[x], template=[("G", G), ("E", E)], grid=(E, K // G, 1), threadgroup=(min(E, 256), 1, 1),
             output_shapes=[(K // G, E)], output_dtypes=[F32])[0]


_TAB = {
    4: """
        constexpr uint E = 256;
        uint t = thread_position_in_grid.x, r = thread_position_in_grid.y;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint g = t; g < K / 4; g += 32) {
            const device uint8_t *p = &P[r * K + 4 * g];
            uint u = uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
            const device float *tb = &T[g * E];
            s0 += tb[((u & 0x03030303u) * 0x01041040u) >> 24];
            s1 += tb[(((u >> 2) & 0x03030303u) * 0x01041040u) >> 24];
            s2 += tb[(((u >> 4) & 0x03030303u) * 0x01041040u) >> 24];
            s3 += tb[(((u >> 6) & 0x03030303u) * 0x01041040u) >> 24];
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (t == 0) {
            float sc = float(S[0]);
            y[r] = static_cast<Ty>(s0 * sc);
            y[r + R] = static_cast<Ty>(s1 * sc);
            y[r + 2 * R] = static_cast<Ty>(s2 * sc);
            y[r + 3 * R] = static_cast<Ty>(s3 * sc);
        }
    """,
    2: """
        constexpr uint E = 16;
        uint t = thread_position_in_grid.x, r = thread_position_in_grid.y;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint g = t; g < K / 2; g += 32) {
            const device uint8_t *p = &P[r * K + 2 * g];
            uint u = uint(p[0]) | (uint(p[1]) << 8);
            const device float *tb = &T[g * E];
            s0 += tb[(u & 3u) | ((u >> 6) & 12u)];
            s1 += tb[((u >> 2) & 3u) | ((u >> 8) & 12u)];
            s2 += tb[((u >> 4) & 3u) | ((u >> 10) & 12u)];
            s3 += tb[((u >> 6) & 3u) | ((u >> 12) & 12u)];
        }
        s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
        if (t == 0) {
            float sc = float(S[0]);
            y[r] = static_cast<Ty>(s0 * sc);
            y[r + R] = static_cast<Ty>(s1 * sc);
            y[r + 2 * R] = static_cast<Ty>(s2 * sc);
            y[r + 3 * R] = static_cast<Ty>(s3 * sc);
        }
    """,
}


def tab_apply(T, packed, scale, G):
    """the table of a row and the packed weights -> y [1, N] BF16"""
    R, K = packed.shape
    k = _kernel(f"tern_tab{G}", ["T", "P", "S"], ["y"], lambda: _TAB[G])
    return k(inputs=[T, packed, scale], template=[("Ty", BF), ("R", R), ("K", K)], grid=(32, R, 1),
             threadgroup=(32, 1, 1), output_shapes=[(1, 4 * R)], output_dtypes=[BF])[0]


_ARITH = {       # one term: v the value of x, f the field (W + 1) of the weight, added to the sum {s}
    "mad": "{s} += v * float(int(f) - 1);",
    "sgn": "{s} += select(0.0f, select(-v, v, f == 2u), f != 1u);",
    "sel": "{s} += select(0.0f, v, (f & 1u) != 0u) + select(0.0f, 2.0f * v, (f & 2u) != 0u);",
}


def _sums(arith, cols, mats):
    """source: the four sums of a packed row of every matrix in mats = [(byte, acc)] (byte(c): the expression
    of the row's byte at column c), in float acc[4].  The layout of mlx-lm's kernel: thread t of the 32 of a
    packed row reads `cols` adjacent columns every 32 cols columns; FP32 sums; simd_sum over the 32 threads."""
    L = [f"float {acc}[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};" for _, acc in mats]
    if arith == "sel":
        L.append("float sx = 0.0f;")
    L.append(f"for (uint i = {cols} * t; i < K; i += {32 * cols}) {{")
    for j in range(cols):
        L.append(f"{{ float v = float(x[i + {j}]);")
        if arith == "sel":
            L.append("sx += v;")
        for byte, acc in mats:
            L.append("{ uint w = " + byte(f"i + {j}") + "; for (uint q = 0; q < 4; q++) { uint f = (w >> (2 * q)) & 3u; "
                     + _ARITH[arith].format(s=f"{acc}[q]") + " } }")
        L.append("}")
    L.append("}")
    if arith == "sel":
        L.append("sx = simd_sum(sx);")
    for _, acc in mats:
        L.append(f"for (uint q = 0; q < 4; q++) {acc}[q] = simd_sum({acc}[q])" + (" - sx;" if arith == "sel" else ";"))
    return "\n".join(L) + "\n"


def _put(y, R, acc, sc):
    return f"for (uint q = 0; q < 4; q++) {y}[r + q * {R}] = static_cast<Ty>({acc}[q] * float({sc}[0]));"


_HEAD = "uint t = thread_position_in_grid.x, r = thread_position_in_grid.y;\n"


def _kind(kind):
    return kind[:3], int(kind[3:])


def row(kind, x, m):
    """one matrix: x [1, K] BF16 -> y [1, N] BF16"""
    R, K = m.weight.shape
    arith, cols = _kind(kind)
    k = _kernel(f"tern_{kind}", ["x", "P", "S"], ["y"], lambda: _HEAD
                + _sums(arith, cols, [(lambda c: f"P[r * K + {c}]", "a")]) + "if (t == 0) { " + _put("y", "R", "a", "S") + " }")
    return k(inputs=[x, m.weight, m.weight_scale], template=[("Ty", BF), ("R", R), ("K", K)], grid=(32, R, 1),
             threadgroup=(32, 1, 1), output_shapes=[(1, 4 * R)], output_dtypes=[BF])[0]


def row3(kind, x, ms):
    """three matrices that read the same row (q, k, v) in one kernel call"""
    Rs, K = [m.weight.shape[0] for m in ms], ms[0].weight.shape[1]
    arith, cols = _kind(kind)
    o1, o2 = Rs[0], Rs[0] + Rs[1]

    def src():
        return (_HEAD + f"uint m = r < {o1} ? 0 : r < {o2} ? 1 : 2;\nr -= m == 0 ? 0 : m == 1 ? {o1} : {o2};\n"
                + _sums(arith, cols, [(lambda c: f"(m == 0 ? P0[r * K + {c}] : m == 1 ? P1[r * K + {c}] : P2[r * K + {c}])", "a")])
                + "if (t == 0) {\nif (m == 0) { " + _put("y0", Rs[0], "a", "S0") + " }\nelse if (m == 1) { "
                + _put("y1", Rs[1], "a", "S1") + " }\nelse { " + _put("y2", Rs[2], "a", "S2") + " } }")
    k = _kernel(f"tern3_{kind}_{Rs[0]}_{Rs[1]}_{Rs[2]}", ["x", "P0", "P1", "P2", "S0", "S1", "S2"], ["y0", "y1", "y2"], src)
    return k(inputs=[x] + [m.weight for m in ms] + [m.weight_scale for m in ms], template=[("Ty", BF), ("K", K)],
             grid=(32, sum(Rs), 1), threadgroup=(32, 1, 1), output_shapes=[(1, 4 * R) for R in Rs],
             output_dtypes=[BF] * 3)


def row2(kind, x, mg, mu, hidden):
    """gate and up (same shape, same row) in one kernel call.  hidden: one output, relu2(gate) * up with a
    rounding to BF16 after every step as MLX does; else the two outputs"""
    R, K = mg.weight.shape
    arith, cols = _kind(kind)

    def src():
        s = _HEAD + _sums(arith, cols, [(lambda c: f"Pg[r * K + {c}]", "g"), (lambda c: f"Pu[r * K + {c}]", "u")]) + "if (t == 0) {\n"
        if hidden:
            return s + ("for (uint q = 0; q < 4; q++) { Ty a = static_cast<Ty>(g[q] * float(Sg[0])); "
                        "Ty b = static_cast<Ty>(u[q] * float(Su[0])); float p = max(float(a), 0.0f); "
                        "Ty c = static_cast<Ty>(p * p); h[r + q * R] = static_cast<Ty>(float(c) * float(b)); } }")
        return s + _put("yg", "R", "g", "Sg") + _put("yu", "R", "u", "Su") + " }"
    k = _kernel(f"tern2_{kind}_{int(hidden)}", ["x", "Pg", "Pu", "Sg", "Su"], ["h"] if hidden else ["yg", "yu"], src)
    out = k(inputs=[x, mg.weight, mu.weight, mg.weight_scale, mu.weight_scale], template=[("Ty", BF), ("R", R), ("K", K)],
            grid=(32, R, 1), threadgroup=(32, 1, 1), output_shapes=[(1, 4 * R)] * (1 if hidden else 2),
            output_dtypes=[BF] * (1 if hidden else 2))
    return out[0] if hidden else out


def apply(kind, m, x):
    """layer m (mlx-lm's BitLinear) on one row x [..., K] with kernel kind"""
    if kind == "mlx-lm":
        return m(x)
    x2 = x if x.ndim == 2 else x.reshape(1, -1)
    if kind.startswith("tab"):
        G = int(kind[3:])
        y = tab_apply(table(x2, G), m.weight, m.weight_scale, G)
    else:
        y = row(kind, x2, m)
    return y if x.ndim == 2 else y.reshape(*x.shape[:-1], m.out_features)


PROJ = [("self_attn", n) for n in ("q_proj", "k_proj", "v_proj", "o_proj")] + \
       [("mlp", n) for n in ("gate_proj", "up_proj", "down_proj")]


def load(a):
    from mlx_lm.utils import load_model
    model, cfg = load_model(Path(a.model))
    print(f"# model {a.model} layers {len(model.layers)}", flush=True)
    return model


def unpack(m):
    """the ternary weights of a layer, int8 [N, K] (numpy)"""
    p = np.array(m.weight)
    return np.concatenate([((p >> (2 * i)) & 3).astype(np.int8) - 1 for i in range(4)], axis=0)


def bf_bits(a):
    """float32 (numpy), every value a BF16 value -> the 16 bits as int32, ordered as the values"""
    b = (a.view(np.uint32) >> 16).astype(np.int32)
    return np.where(b & 0x8000, -(b & 0x7FFF), b)


def round_bf(v):
    """float64 -> the nearest BF16 value (ties to even), as float32"""
    f = v.astype(np.float32)                                  # one rounding to 24 bits: exact enough to rank
    u = f.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return u.astype(np.uint32).view(np.float32)


def cmd_check(a):
    model = load(a)
    rng = np.random.default_rng(a.seed)
    print("# check layer matrix NxK kernel not_correctly_rounded largest_ulp_difference (of N outputs, against the "
          "exact product in float64)")
    for l in a.layers:
        for grp, nm in PROJ:
            m = getattr(getattr(model.layers[l], grp), nm)
            N, K = m.out_features, m.in_features
            x = mx.array(rng.standard_normal((1, 1, K)).astype(np.float32)).astype(BF)
            xe = np.array(x.astype(F32)).astype(np.float64).reshape(K)
            ye = (unpack(m).astype(np.float64) @ xe) * float(np.array(m.weight_scale.astype(F32))[0])
            ref = bf_bits(round_bf(ye))
            for kind in a.kernels:
                y = np.array(apply(kind, m, x).astype(F32)).reshape(N)
                d = np.abs(bf_bits(y) - ref)
                print(f"check {l} {nm} {N}x{K} {kind} {int((d > 0).sum())} {int(d.max())}", flush=True)


def meter_or_none():
    try:                            # component joules (energy/ioenergy.c), if built
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "energy"))
        from ioenergy import Meter
        return Meter()
    except (ImportError, OSError):
        return None


def cmd_bench(a):
    """units of a layer alone: 30 layers' weights in one graph, evaluated for --secs, interleaved"""
    import mlx.nn as nn
    model = load(a)
    meter = meter_or_none()
    L = [{nm: getattr(getattr(layer, grp), nm) for grp, nm in PROJ} for layer in model.layers]
    x = mx.random.normal((1, 2560)).astype(BF)
    xd = mx.random.normal((1, 6912)).astype(BF)
    mx.eval(x, xd)
    units = []                                               # (unit, weights, kernel, layer -> arrays)
    for nm, v in (("q_proj", x), ("k_proj", x), ("gate_proj", x), ("down_proj", xd)):
        for kind in a.kernels:
            units.append((nm, L[0][nm].weight.size * 4, kind, lambda o, nm=nm, kind=kind, v=v: [apply(kind, o[nm], v)]))
    for kind in a.fused:
        qkv, gu = ("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")
        nq, ng = (sum(L[0][n].weight.size * 4 for n in g) for g in (qkv, gu))
        units += [
            ("q,k,v", nq, kind + " x3", lambda o, kind=kind: [row(kind, x, o[n]) for n in qkv]),
            ("q,k,v", nq, kind + " fused", lambda o, kind=kind: row3(kind, x, [o[n] for n in qkv])),
            ("gate,up", ng, kind + " x2", lambda o, kind=kind: [row(kind, x, o[n]) for n in gu]),
            ("gate,up", ng, kind + " fused", lambda o, kind=kind: row2(kind, x, o["gate_proj"], o["up_proj"], False)),
            ("relu2(gate)*up", ng, kind + " x2, 2 MLX ops", lambda o, kind=kind:
                [nn.relu2(row(kind, x, o["gate_proj"])) * row(kind, x, o["up_proj"])]),
            ("relu2(gate)*up", ng, kind + " fused", lambda o, kind=kind:
                [row2(kind, x, o["gate_proj"], o["up_proj"], True)]),
        ]
    class One:                                               # the first packed row of gate_proj: a call with no work
        def __init__(self, m):
            self.weight, self.weight_scale = m.weight[:1] + 0, m.weight_scale
    for o in L:
        o["one"] = One(o["gate_proj"])
    mx.eval([o["one"].weight for o in L])
    units.append(("one packed row of gate_proj", 4 * 2560, a.fused[0], lambda o: [row(a.fused[0], x, o["one"])]))
    print("# bench unit kernel us_per_call weights_per_s packed_GB_per_s uJ_per_call GPU_uJ_per_call watts")
    ts, es = {}, {}
    for rnd in range(a.rounds + 1):
        for i, (unit, w, kind, f) in enumerate(units):
            reps = 1 if not rnd else max(1, int(a.secs / (30 * min(ts[i]))) if i in ts else 3)
            mx.synchronize()
            e0 = meter.read() if meter else None
            t = time.perf_counter()
            for rep in range(reps):
                mx.eval([f(o) for o in L])
            mx.synchronize()
            dt = (time.perf_counter() - t) / (reps * 30)
            ej = (meter.read() - e0) / (reps * 30) if meter else np.zeros(5)
            if rnd:
                ts.setdefault(i, []).append(dt)
                if rnd > 1 and dt == min(ts[i][1:]):
                    es[i] = ej
    for i, (unit, w, kind, f) in enumerate(units):
        t = min(ts[i][1:])
        print(f"bench {unit} | {kind} | {t * 1e6:.1f} {w / t / 1e9:.0f}e9 {w / 4 / t / 1e9:.1f} "
              f"{es[i].sum() * 1e6:.0f} {es[i][1] * 1e6:.0f} {es[i].sum() / t:.1f}", flush=True)


class Rows:
    """the ternary layers of the model with kernel `kind` when a call has one row (more rows: the weights
    unpacked to BF16 in the call and MLX's GEMM, as arm hybrid of mlx_bitnet_prefill.py).
    fuse 0: one dispatch a matrix; 1: q, k, v in one dispatch and gate, up in one; 2: also relu2(gate) * up in
    the gate, up dispatch (the layer's mlp is replaced)"""

    def __init__(self, model, kind, fuse=0):
        from mlx_bitnet_prefill import unpack_bf
        self.model, self.kind, self.fuse, self.unpack = model, kind, fuse, unpack_bf
        self.orig = [({nm: getattr(getattr(layer, grp), nm) for grp, nm in PROJ}, layer.mlp) for layer in model.layers]

    def many(self, m, x):
        return mx.matmul(x, self.unpack(m.weight, m.weight_scale).T)

    def one(self, m):
        def f(x):
            if x.size != m.in_features:
                return self.many(m, x)
            if self.kind == "mlx-lm":
                return m(x)
            return row(self.kind, x.reshape(1, -1), m).reshape(*x.shape[:-1], -1)
        return f

    def group(self, ms, call):
        """shims of matrices that read the same row: the first computes all, the others return theirs"""
        st = {}

        def shim(n):
            def f(x):
                if x.size != ms[0].in_features:
                    return self.many(ms[n], x)
                if n == 0:
                    st["x"], st["y"] = x, call(x.reshape(1, -1))
                assert st["x"] is x
                return st["y"][n].reshape(*x.shape[:-1], -1)
            return f
        return [shim(n) for n in range(len(ms))]

    def install(self):
        for layer, (o, mlp) in zip(self.model.layers, self.orig):
            at = layer.self_attn
            if self.fuse and self.kind != "mlx-lm":
                qkv = [o["q_proj"], o["k_proj"], o["v_proj"]]
                at.q_proj, at.k_proj, at.v_proj = self.group(qkv, lambda x, qkv=qkv: row3(self.kind, x, qkv))
                g, u = o["gate_proj"], o["up_proj"]
                mlp.gate_proj, mlp.up_proj = self.group([g, u], lambda x, g=g, u=u: row2(self.kind, x, g, u, False))
            else:
                for nm in ("q_proj", "k_proj", "v_proj"):
                    setattr(at, nm, self.one(o[nm]))
                mlp.gate_proj, mlp.up_proj = self.one(o["gate_proj"]), self.one(o["up_proj"])
            at.o_proj, mlp.down_proj = self.one(o["o_proj"]), self.one(o["down_proj"])
            if self.fuse == 2 and self.kind != "mlx-lm":
                def f(x, mlp=mlp, g=o["gate_proj"], u=o["up_proj"]):
                    if x.size != g.in_features:
                        return mlp(x)
                    h = row2(self.kind, x.reshape(1, -1), g, u, True).reshape(*x.shape[:-1], -1)
                    return mlp.down_proj(mlp.ffn_sub_norm(h))
                layer.mlp = f

    def restore(self):
        for layer, (o, mlp) in zip(self.model.layers, self.orig):
            layer.mlp = mlp
            for grp, nm in PROJ:
                setattr(getattr(layer, grp), nm, o[nm])


def cmd_decode(a):
    """a generation step (one token through the model with mlx-lm's KV cache, logits evaluated) per arm"""
    from mlx_lm.models.cache import make_prompt_cache
    model = load(a)
    arms = {}
    for name in a.arms:
        kind, _, f = name.partition("+")
        arms[name] = Rows(model, kind, {"": 0, "f": 1, "ff": 2}[f])
    meter = meter_or_none()
    print("# decode context arm ms_per_token_least ms_per_token_largest tokens_per_s over_first_arm "
          "max|dlogit| top1_agreement bits (logits of the timed steps against the first arm)")
    if meter:
        print("# decodeJ context arm mJ_per_token watts " + " ".join(f"{c}_mJ" for c in meter.SHORT))
    for C in a.context:
        toks = mx.array(np.random.default_rng(a.seed).integers(0, 128000, (1, C + a.steps)))
        ts, es, ys = {n: [] for n in arms}, {}, {}
        for rnd in range(a.rounds + 1):
            for name, arm in arms.items():
                cache = make_prompt_cache(model)
                arm.install()
                try:
                    mx.eval(model(toks[:, :C], cache=cache)[:, -1])
                    mx.eval(model(toks[:, C:C + 1], cache=cache))
                    mx.synchronize()
                    out = []
                    e0 = meter.read() if meter else None
                    t = time.perf_counter()
                    for i in range(1, a.steps):
                        y = model(toks[:, C + i:C + i + 1], cache=cache)
                        mx.eval(y)
                        out.append(y)
                    mx.synchronize()
                    dt = (time.perf_counter() - t) / (a.steps - 1)
                    ej = (meter.read() - e0) / (a.steps - 1) if meter else None
                finally:
                    arm.restore()
                ys[name] = mx.concatenate(out, axis=1)[0].astype(F32)
                mx.eval(ys[name])
                if rnd:
                    ts[name].append(dt)
                    if meter and dt == min(ts[name]):
                        es[name] = ej
        first = a.arms[0]
        for n in arms:
            lo = min(ts[n])
            d = mx.max(mx.abs(ys[n] - ys[first])).item()
            top = mx.mean(mx.argmax(ys[n], axis=-1) == mx.argmax(ys[first], axis=-1)).item()
            print(f"decode {C} {n} {lo * 1e3:.2f} {max(ts[n]) * 1e3:.2f} {1 / lo:.1f} {min(ts[first]) / lo:.3f} "
                  f"{d:.4f} {top:.4f} {'equal' if mx.array_equal(ys[n], ys[first]).item() else 'different'}", flush=True)
            if meter:
                print(f"decodeJ {C} {n} {es[n].sum() * 1e3:.1f} {es[n].sum() / lo:.2f} "
                      + " ".join(f"{x * 1e3:.1f}" for x in es[n]), flush=True)


def cmd_split(a):
    """mlx-lm's generation step with the ternary layers replaced by a copy of their input (cut or repeated to
    N values), without the output head, and without both"""
    from mlx_lm.models.cache import make_prompt_cache
    model = load(a)
    arm = Rows(model, "mlx-lm")

    def stub(m):
        N, K = m.out_features, m.in_features
        return lambda x: mx.concatenate([x] * -(-N // K), axis=-1)[..., :N]

    def step(tok, cache, head):
        h = model.model(tok, cache)
        return model.model.embed_tokens.as_linear(h) if head else h

    C = a.context[0]
    toks = mx.array(np.random.default_rng(a.seed).integers(0, 128000, (1, C + a.steps)))
    ts = {}
    for rnd in range(a.rounds + 1):
        for tern in (True, False):
            for head in (True, False):
                cache = make_prompt_cache(model)
                arm.install()
                try:
                    mx.eval(model(toks[:, :C], cache=cache)[:, -1])
                    if not tern:
                        for layer, (o, mlp) in zip(model.layers, arm.orig):
                            for grp, nm in PROJ:
                                setattr(getattr(layer, grp), nm, stub(o[nm]))
                    mx.eval(step(toks[:, C:C + 1], cache, head))
                    mx.synchronize()
                    t = time.perf_counter()
                    for i in range(1, a.steps):
                        mx.eval(step(toks[:, C + i:C + i + 1], cache, head))
                    mx.synchronize()
                    dt = (time.perf_counter() - t) / (a.steps - 1)
                finally:
                    arm.restore()
                if rnd:
                    ts.setdefault((tern, head), []).append(dt)
    print("# split context ternary_layers head ms_per_token_least ms_per_token_largest")
    for (tern, head), v in ts.items():
        print(f"split {C} {'mlx-lm' if tern else 'copy'} {'yes' if head else 'no'} {min(v) * 1e3:.2f} {max(v) * 1e3:.2f}", flush=True)
    full, nohead, notern, none = (min(ts[k]) * 1e3 for k in ((True, True), (True, False), (False, True), (False, False)))
    print(f"# of {full:.2f} ms: ternary layers {full - notern:.2f} (without the head {nohead - none:.2f}), head "
          f"{full - nohead:.2f} (without the ternary layers {notern - none:.2f}), the rest {none:.2f}")


def cmd_power(a):
    """--minutes of generation steps per arm: the measured power into the machine (published about once a
    minute, energy/README.md) beside the component estimates of the same minute"""
    from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
    model = load(a)
    meter = meter_or_none()
    assert meter, "build energy/ first (make -C energy)"
    C, B = a.context[0], 64
    toks = mx.array(np.random.default_rng(a.seed).integers(0, 128000, (1, C + B)))
    print("# power arm minute seconds tokens_per_s system_W components_W system_mJ_per_token components_mJ_per_token "
          + " ".join(f"{c}_W" for c in meter.SHORT) + "   (the first publication of an arm starts its first minute)")
    for name in a.arms:
        kind, _, f = name.partition("+")
        arm = Rows(model, kind, {"": 0, "f": 1, "ff": 2}[f])
        cache = make_prompt_cache(model)
        arm.install()
        try:
            mx.eval(model(toks[:, :C], cache=cache)[:, -1])
            last, pubs, n = meter.system(), 0, 0
            while pubs <= a.minutes:
                for i in range(B):
                    mx.eval(model(toks[:, C + i:C + i + 1], cache=cache))
                trim_prompt_cache(cache, B)
                n += B
                cur = meter.system()
                if cur[1] != last[1]:
                    now, comp = time.perf_counter(), meter.read()
                    if pubs:
                        sw, cw, tps = (cur[0] - last[0]) / (cur[1] - last[1]), (comp - comp0) / (now - t0), (n - n0) / (now - t0)
                        print(f"power {name} {pubs} {now - t0:.1f} {tps:.1f} {sw:.2f} {cw.sum():.2f} {sw / tps * 1e3:.1f} "
                              f"{cw.sum() / tps * 1e3:.1f} " + " ".join(f"{x:.2f}" for x in cw), flush=True)
                    last, comp0, t0, n0, pubs = cur, comp, now, n, pubs + 1
        finally:
            arm.restore()


def cmd_patch(a):
    """mlx-lm's kernel source with its four multiply lines replaced by the select of sgn4, in mlx-lm's own
    layers: a forward of T tokens (no cache, logits of all positions), time and bits against the original"""
    import inspect
    import mlx_lm.models.bitlinear_layers as bl
    src = inspect.getsource(bl.make_bitlinear_kernel)
    old = src[src.index("sum[0] += v[j]"):src.index("}", src.index("sum[3] += v[j]"))]
    body = src[src.index('source = """') + 12:]
    body = body[:body.index('"""')].replace(old, "for (int q = 0; q < 4; q++) { uint f = (w >> (2 * q)) & 3; "
                                                 + _ARITH["sgn"].format(s="sum[q]").replace("v", "v[j]") + " }\n")
    assert "select" in body
    kernels = {"mlx-lm": bl._bitlinear_kernel,
               "select": mx.fast.metal_kernel(name="bitlinear_matmul_select", input_names=["x", "packed_weights", "weight_scale"],
                                              output_names=["out"], source=body)}
    model = load(a)
    print("# replaced in mlx-lm's kernel: " + " ".join(old.split()))
    print("# patch tokens mlx-lm_ms select_ms gain logits")
    rng = np.random.default_rng(a.seed)
    try:
        for T in a.tokens:
            toks = mx.array(rng.integers(0, 128000, (1, T)))
            out, ts = {}, {}
            for rnd in range(a.rounds + 1):
                for name, k in kernels.items():
                    bl._bitlinear_kernel = k
                    reps = max(1, 64 // T)
                    mx.synchronize()
                    t = time.perf_counter()
                    for _ in range(reps):
                        out[name] = model(toks)
                        mx.eval(out[name])
                    mx.synchronize()
                    if rnd:
                        ts.setdefault(name, []).append((time.perf_counter() - t) / reps)
            lo = {n: min(v) for n, v in ts.items()}
            print(f"patch {T} {lo['mlx-lm'] * 1e3:.2f} {lo['select'] * 1e3:.2f} {lo['mlx-lm'] / lo['select']:.3f} "
                  f"{'equal' if mx.array_equal(out['mlx-lm'], out['select']).item() else 'DIFFERENT'}", flush=True)
    finally:
        bl._bitlinear_kernel = kernels["mlx-lm"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "bench", "split", "decode", "power", "patch"])
    ap.add_argument("--model", default=os.path.expanduser("~/models/bitnet-b1.58-2B-4T"))
    ap.add_argument("--kernels", type=lambda s: s.split(","), default=["mlx-lm", "tab4", "tab2", "mad4", "sel4", "sgn1", "sgn4"])
    ap.add_argument("--layers", type=lambda s: [int(v) for v in s.split(",")], default=[0, 14, 29])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--fused", type=lambda s: s.split(","), default=["sgn4"])
    ap.add_argument("--secs", type=float, default=1.0)
    ap.add_argument("--arms", type=lambda s: s.split(","), default=["mlx-lm", "sgn4", "sgn4+f", "sgn4+ff"])
    ap.add_argument("--context", type=lambda s: [int(v) for v in s.split(",")], default=[512])
    ap.add_argument("--steps", type=int, default=129)
    ap.add_argument("--minutes", type=int, default=3)
    ap.add_argument("--tokens", type=lambda s: [int(v) for v in s.split(",")], default=[1, 4, 64, 512, 2048])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    print(f"# mlx_ternrow {' '.join(sys.argv[1:])} mlx {mx.__version__} {time.ctime()}", flush=True)
    {"check": cmd_check, "bench": cmd_bench, "split": cmd_split, "decode": cmd_decode, "power": cmd_power, "patch": cmd_patch}[a.cmd](a)
    print("# MLX_TERNROW_DONE", flush=True)


if __name__ == "__main__":
    main()
