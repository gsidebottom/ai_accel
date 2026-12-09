"""Speculative decoding on MLX with mlx-lm's own speculative_generate_step: a small draft model proposes k
tokens, the target model checks them in one pass of k + 1 rows, and the output is the target's own greedy
output (up to near-ties between a pass of one row and a pass of several).

  rows MODEL DRAFT PARQUET   time of one target pass against its number of rows, after a prefill of --len
                             tokens; time of one draft step on the GPU and on MLX's CPU stream
  gen  MODEL DRAFT PARQUET   per prompt: greedy generation of --gen tokens without a draft, then with k
                             draft tokens for each k in --ks; arms "gpu" and "cpu" place the draft model
                             --taus adds arms "tauT": our own loop (spec_adaptive) that stops a draft after
                             the first token whose draft probability is below T, at most --kmax tokens
  margin MODEL DRAFT PARQUET per prompt and k: the speculative output is fed back to the target one row at a
                             time; per step, how far the token it chose lies below the one-row pass's best
                             token (FP32 log-probabilities of the model's BF16 logits; 0 = same token or tie)

  power MODEL DRAFT PARQUET  the arms of gen, each repeated over the prompts for --minutes published minutes of
                             the measured system power (energy/ioenergy.py minutes); the time per token is
                             of whole cycles of the prompts

Run with the mlx-lowp venv; --timeout stops the process (SIGALRM) after that many seconds."""
import argparse
import os
import signal
import sys
import time

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "energy"))
try:                                # component joules of every timed generation (energy/ioenergy.c), if built
    from ioenergy import Meter, minutes
    METER = Meter()
except (ImportError, OSError):
    METER = None


def energy_line(pi, arm, k, e0, secs, ngen):
    """the genJ line of one timed generation: joules since the reading e0, per token, and by component"""
    if METER is None:
        return
    e = METER.read() - e0
    print(f"genJ {pi} {arm} {k} {e.sum():.2f} {e.sum() / ngen * 1e3:.1f} {e.sum() / secs:.2f} "
          + " ".join(f"{x:.2f}" for x in e), flush=True)


class OnCPU:
    """a model whose calls run on MLX's CPU stream"""

    def __init__(self, model):
        self._m = model

    def __call__(self, *a, **kw):
        with mx.stream(mx.cpu):
            return self._m(*a, **kw)

    def __getattr__(self, name):
        return getattr(self._m, name)


def wikitext_ids(tok, parquet):
    import pyarrow.parquet as pq
    return tok.encode("\n\n".join(pq.read_table(parquet).column("text").to_pylist()))


def weight_bytes(model):
    return sum(v.nbytes for _, v in tree_flatten(model.parameters()))


def prefill(model, cache, ids, step=2048):
    for i in range(0, len(ids), step):
        model(mx.array(ids[i:i + step])[None], cache=cache)
        mx.eval([c.state for c in cache])
    mx.clear_cache()


def rewind(cache, n):
    trim_prompt_cache(cache, cache[0].offset - n)


def pass_time(model, cache, toks, reps):
    """median seconds of one pass over the rows toks (argmax of every row evaluated), cache restored"""
    base = cache[0].offset
    ts = []
    for _ in range(reps + 1):
        y = mx.array(toks)[None]
        mx.synchronize()
        t0 = time.perf_counter()
        out = mx.argmax(model(y, cache=cache)[0], axis=-1)
        mx.eval(out)
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
        rewind(cache, base)
    return float(np.median(ts[1:]))


def spec_adaptive(last, model, draft, mcache, dcache, kmax, tau, ngen):
    """greedy speculative decoding as in mlx-lm's speculative_generate_step, but the draft stops after the
    first token whose probability under the draft model is below tau (that token is still proposed), or
    after kmax tokens.  Yields (token, from_draft)."""
    y = last
    draft_y = last
    ntoks = 0
    while ntoks < ngen:
        ds = []
        dy = draft_y
        for _ in range(min(kmax, ngen - ntoks)):
            lg = draft(dy[None], cache=dcache)[0, -1].astype(mx.float32)
            t = mx.argmax(lg)
            pr = mx.exp(lg[t] - mx.logsumexp(lg))
            mx.eval(t, pr)
            ds.append(t.item())
            dy = t.reshape(1).astype(mx.uint32)
            if pr.item() < tau:
                break
        nd = len(ds)
        y = mx.concatenate([y, mx.array(ds, mx.uint32)])
        toks = mx.argmax(model(y[None], cache=mcache)[0, -(nd + 1):], axis=-1).tolist()
        n = 0
        while n < nd and toks[n] == ds[n] and ntoks < ngen:
            n += 1
            ntoks += 1
            yield toks[n - 1], True
        if ntoks < ngen:
            ntoks += 1
            yield toks[n], False
        trim_prompt_cache(mcache, nd - n)
        trim_prompt_cache(dcache, max(nd - n - 1, 0))
        if ntoks == ngen:
            # leave both caches as after the tokens yielded, like mlx-lm's loop
            break
        y = mx.array([toks[n]], mx.uint32)
        draft_y = y if n < nd else mx.array([ds[-1], toks[n]], mx.uint32)


def rows(model_dir, draft_dir, parquet, L, ns, reps):
    model, tok = load(model_dir)
    draft, _ = load(draft_dir)
    ids = wikitext_ids(tok, parquet)
    wb, db = weight_bytes(model), weight_bytes(draft)
    print(f"# mlx_specdec rows {model_dir} ({wb / 1e9:.2f} GB) draft {draft_dir} ({db / 1e9:.2f} GB) "
          f"mlx {mx.__version__} {time.ctime()} context {L}")
    cont = ids[1000 + L:1000 + L + max(ns)]
    cache = make_prompt_cache(model)
    prefill(model, cache, ids[1000:1000 + L])
    print("# pass model rows ms ms_per_row weights_GB_per_s over_one_row")
    t1 = None
    for n in ns:
        t = pass_time(model, cache, cont[:n], reps)
        t1 = t1 or t
        print(f"pass target {n} {t * 1e3:.2f} {t / n * 1e3:.2f} {wb / t / 1e9:.0f} {t / t1:.2f}", flush=True)
    for name, m in (("draft_gpu", draft), ("draft_cpu", OnCPU(draft))):
        cache = make_prompt_cache(draft)
        prefill(m, cache, ids[1000:1000 + L])
        for n in (1, 2, 4, 8):
            t = pass_time(m, cache, cont[:n], reps)
            print(f"pass {name} {n} {t * 1e3:.2f} {t / n * 1e3:.2f} {db / t / 1e9:.0f} -", flush=True)
    print("# SPECDEC_DONE", flush=True)


def gen(model_dir, draft_dir, parquet, L, nprompts, ngen, ks, devs, taus=(), kmax=14, draft_ctx=0,
        draft_layers=0):
    """draft_ctx > 0: the draft model sees only the last draft_ctx tokens of the prompt;
    draft_layers > 0: the draft model keeps only its first draft_layers blocks (then norm and head)"""
    model, tok = load(model_dir)
    draft, _ = load(draft_dir)
    if draft_layers:
        draft.model.layers = draft.model.layers[:draft_layers]
    ids = wikitext_ids(tok, parquet)
    DL = min(draft_ctx, L - 1) if draft_ctx else L - 1
    print(f"# mlx_specdec gen {model_dir} draft {draft_dir} mlx {mx.__version__} {time.ctime()} "
          f"context {L} prompts {nprompts} gen {ngen} ks {ks} draft on {devs} taus {list(taus)} kmax {kmax} "
          f"draft context {DL} draft blocks {len(draft.model.layers)}")
    print("# gen prompt arm k seconds ms_per_token speedup from_draft target_passes first_mismatch(0=none)",
          flush=True)
    if METER:
        print("# genJ prompt arm k joules mJ_per_token watts " + " ".join(f"{c}_J" for c in Meter.SHORT), flush=True)
    stride = max(1, (len(ids) - 1000 - L - 1) // max(1, nprompts))
    drafts = {"gpu": draft, "cpu": OnCPU(draft)}
    for pi in range(nprompts):
        prompt = ids[1000 + pi * stride:1000 + pi * stride + L]
        mcache = make_prompt_cache(model)
        prefill(model, mcache, prompt[:-1])
        dcache = make_prompt_cache(draft)
        prefill(draft, dcache, prompt[:-1][-DL:])
        last = mx.array(prompt[-1:])
        tb = None
        for rd in range(2):                     # the first pass over the baseline warms up; the second is kept
            mx.synchronize()
            e0 = METER.read() if METER else None
            t0 = time.perf_counter()
            ref = [int(t) for t, _ in generate_step(last, model, max_tokens=ngen, prompt_cache=mcache)]
            tb = time.perf_counter() - t0
            mx.synchronize()
            if rd:
                energy_line(pi, "base", 0, e0, tb, ngen)
            rewind(mcache, L - 1)
        print(f"gen {pi} base 0 {tb:.3f} {tb / ngen * 1e3:.2f} 1.000 0 {ngen} 0", flush=True)
        for dev in devs:
            for k in ks:
                mx.synchronize()
                e0 = METER.read() if METER else None
                t0 = time.perf_counter()
                out, fd = [], 0
                for t, _, from_draft in speculative_generate_step(
                        last, model, drafts[dev], num_draft_tokens=k, max_tokens=ngen,
                        prompt_cache=mcache + dcache):
                    out.append(int(t))
                    fd += bool(from_draft)
                ts = time.perf_counter() - t0
                mx.synchronize()
                energy_line(pi, dev, k, e0, ts, ngen)
                rewind(mcache, L - 1)
                rewind(dcache, DL)
                first = next((i + 1 for i, (a, b) in enumerate(zip(ref, out)) if a != b), 0)
                print(f"gen {pi} {dev} {k} {ts:.3f} {ts / ngen * 1e3:.2f} {tb / ts:.3f} {fd} {len(out) - fd} "
                      f"{first}", flush=True)
        for tau in taus:
            mx.synchronize()
            e0 = METER.read() if METER else None
            t0 = time.perf_counter()
            out, fd = [], 0
            for t, from_draft in spec_adaptive(last, model, draft, mcache, dcache, kmax, tau, ngen):
                out.append(int(t))
                fd += bool(from_draft)
            ts = time.perf_counter() - t0
            mx.synchronize()
            energy_line(pi, f"tau{tau:g}", kmax, e0, ts, ngen)
            rewind(mcache, L - 1)
            rewind(dcache, DL)
            first = next((i + 1 for i, (a, b) in enumerate(zip(ref, out)) if a != b), 0)
            print(f"gen {pi} tau{tau:g} {kmax} {ts:.3f} {ts / ngen * 1e3:.2f} {tb / ts:.3f} {fd} {len(out) - fd} "
                  f"{first}", flush=True)
        del mcache, dcache
        mx.clear_cache()
    print("# SPECDEC_DONE", flush=True)


def power(model_dir, draft_dir, parquet, L, nprompts, ngen, ks, taus, kmax, nmin):
    model, tok = load(model_dir)
    draft, _ = load(draft_dir)
    ids = wikitext_ids(tok, parquet)
    print(f"# mlx_specdec power {model_dir} draft {draft_dir} mlx {mx.__version__} {time.ctime()} "
          f"context {L} prompts {nprompts} gen {ngen} ks {ks} taus {list(taus)} kmax {kmax} minutes {nmin}")
    print("# power arm k system_W component_W ms_per_token system_mJ_per_token component_mJ_per_token generations "
          "W_of_each_minute | " + " ".join(f"{c}_W" for c in Meter.SHORT), flush=True)
    stride = max(1, (len(ids) - 1000 - L - 1) // max(1, nprompts))
    P = []
    for pi in range(nprompts):
        prompt = ids[1000 + pi * stride:1000 + pi * stride + L]
        mcache, dcache = make_prompt_cache(model), make_prompt_cache(draft)
        prefill(model, mcache, prompt[:-1])
        prefill(draft, dcache, prompt[:-1])
        P.append((mcache, dcache, mx.array(prompt[-1:])))
    for arm, k in [("base", 0)] + [("gpu", k) for k in ks] + [(f"tau{tau:g}", tau) for tau in taus]:
        st = [0]

        def work():
            mcache, dcache, last = P[st[0] % nprompts]
            st[0] += 1
            if arm == "base":
                it = generate_step(last, model, max_tokens=ngen, prompt_cache=mcache)
            elif arm == "gpu":
                it = speculative_generate_step(last, model, draft, num_draft_tokens=k, max_tokens=ngen,
                                               prompt_cache=mcache + dcache)
            else:
                it = spec_adaptive(last, model, draft, mcache, dcache, kmax, k, ngen)
            assert sum(1 for _ in it) == ngen
            mx.synchronize()
            rewind(mcache, L - 1)
            rewind(dcache, L - 1)
        work()
        sw, per, cw, calls = minutes(METER, work, nmin)
        full = calls[:len(calls) // nprompts * nprompts] or calls
        s = sum(full) / len(full) / ngen
        print(f"power {arm} {k:g} {sw:.2f} {cw.sum():.2f} {s * 1e3:.2f} {sw * s * 1e3:.1f} {cw.sum() * s * 1e3:.1f} "
              f"{len(calls)} " + ",".join(f"{w:.2f}" for w in per) + " | " + " ".join(f"{x:.2f}" for x in cw), flush=True)
    print("# SPECDEC_DONE", flush=True)


def margin(model_dir, draft_dir, parquet, L, nprompts, ngen, ks):
    import mlx.nn as nn
    model, tok = load(model_dir)
    draft, _ = load(draft_dir)
    ids = wikitext_ids(tok, parquet)
    print(f"# mlx_specdec margin {model_dir} draft {draft_dir} mlx {mx.__version__} {time.ctime()} "
          f"context {L} prompts {nprompts} gen {ngen} ks {ks}")
    print("# marginstep prompt k step margin_nats top2_gap_nats   (only steps whose token is not the one-row best)")
    print("# margin prompt k differing_steps exact_ties max_margin_nats median_top2_gap_at_differing", flush=True)
    stride = max(1, (len(ids) - 1000 - L - 1) // max(1, nprompts))
    for pi in range(nprompts):
        prompt = ids[1000 + pi * stride:1000 + pi * stride + L]
        mcache = make_prompt_cache(model)
        prefill(model, mcache, prompt[:-1])
        dcache = make_prompt_cache(draft)
        prefill(draft, dcache, prompt[:-1])
        last = mx.array(prompt[-1:])
        for k in ks:
            out = [int(t) for t, _, _ in speculative_generate_step(
                last, model, draft, num_draft_tokens=k, max_tokens=ngen, prompt_cache=mcache + dcache)]
            mx.synchronize()
            rewind(mcache, L - 1)
            rewind(dcache, L - 1)
            y, ms, gaps, ties = last, [], [], 0
            for i, t in enumerate(out):
                lp = nn.log_softmax(model(y[None], cache=mcache)[0, -1].astype(mx.float32))
                top = mx.sort(lp)[-2:]
                mx.eval(lp, top)
                m = top[1].item() - lp[t].item()
                if int(mx.argmax(lp)) != t:
                    g = top[1].item() - top[0].item()
                    ms.append(m)
                    gaps.append(g)
                    ties += m == 0
                    print(f"marginstep {pi} {k} {i + 1} {m:.4f} {g:.4f}")
                y = mx.array([t])
            rewind(mcache, L - 1)
            print(f"margin {pi} {k} {len(ms)} {ties} {max(ms, default=0):.4f} "
                  f"{float(np.median(gaps)) if gaps else 0:.4f}", flush=True)
        del mcache, dcache
        mx.clear_cache()
    print("# SPECDEC_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rows", "gen", "power", "margin"])
    ap.add_argument("--minutes", type=int, default=3)
    ap.add_argument("model")
    ap.add_argument("draft")
    ap.add_argument("parquet")
    ap.add_argument("--len", type=int, default=2048)
    ap.add_argument("--ns", default="1,2,3,4,6,8,12,16,24,32,48,64")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--ks", default="1,2,3,4,6,8,12")
    ap.add_argument("--draft-on", default="gpu")
    ap.add_argument("--taus", default="")
    ap.add_argument("--kmax", type=int, default=14)
    ap.add_argument("--draft-ctx", type=int, default=0)
    ap.add_argument("--draft-layers", type=int, default=0)
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    signal.alarm(a.timeout)
    if a.cmd == "rows":
        rows(a.model, a.draft, a.parquet, a.len, [int(v) for v in a.ns.split(",")], a.reps)
    elif a.cmd == "power":
        power(a.model, a.draft, a.parquet, a.len, a.prompts, a.gen, [int(v) for v in a.ks.split(",") if v],
              [float(v) for v in a.taus.split(",") if v], a.kmax, a.minutes)
    elif a.cmd == "margin":
        margin(a.model, a.draft, a.parquet, a.len, a.prompts, a.gen, [int(v) for v in a.ks.split(",")])
    else:
        gen(a.model, a.draft, a.parquet, a.len, a.prompts, a.gen, [int(v) for v in a.ks.split(",") if v],
            [d for d in a.draft_on.split(",") if d], [float(v) for v in a.taus.split(",") if v], a.kmax,
            a.draft_ctx, a.draft_layers)


if __name__ == "__main__":
    main()
