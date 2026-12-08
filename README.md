# ai_accel

Making generative AI engines run faster with fast and accurate matrix multiplication schemes, and with
frameworks that optimize the use of memory bandwidth.  The work starts on Apple silicon (CPU with SME, and the
GPU through Metal and MLX); GPUs and other AI accelerators are to follow.

Every speed in this repository is a measurement on one machine, an Apple M4 Pro (64 GB), with the log beside
it under `fastmm/results/` or `ternary/results/`.  Every accuracy claim is against an exact or higher-precision
reference, never against the vendor's product.

## What is here

| path | what |
|---|---|
| `fastmm/` | A C library (`fmm.h`, `libfmm.a`) for C = A B on large f32 or f64 matrices: recursion levels of fast schemes run as fused streaming passes over Accelerate's GEMM, with a planner that picks the plan from a calibration under an error budget.  Its own `README.md` has the build, the entry points and the file list. |
| `fastmm/rust/` | The same library as a Rust crate (`fmm`), bit for bit equal to the C library, with a GPU feature; also the programs `lowperr` (16-bit error of scheme levels) and `ternadd` (addition counts for ternary matrices). |
| `fastmm/lowp/` | Low-precision and LLM work on MLX: scheme levels as fused Metal kernels inside mlx-lm's layers, prefill timing, the CPU and GPU row split, speculative decoding, exact integer schemes for ternary models, and BitNet prefill. |
| `ternary/` | 1.58-bit (ternary) models: unpacking BitNet's weights, addition counts, and the prefill results. |
| `energy/` | An energy meter for Apple silicon that needs no root: IOReport's per-component estimates (CPU, GPU, memory) and the measured power into the machine, checked against each other (`energy/README.md`). |
| `dps48/` | The straight-line programs of the rank-48 4x4 scheme that the library and the tools read (`dps48/README.md` has the sources and licences). |
| `doc/` | `fastmm_plan.md`, the running log of the work since 2026-10-24 (every result, negative ones included); the report `matmul_mixed_levels.pdf`; the accuracy study `matmul_4x4_rank48_accurate262.pdf`. |

## Results so far

Matrix products (f32 and f64, CPU):
- The planner's mixed plans are 1.38x to 1.89x faster than Accelerate's GEMM at n = 6912 to 13824 under the
  default error budget, with less error than the GEMM itself (`doc/matmul_mixed_levels.pdf`).
- Sharing a level's f32 products between the CPU's SME units and the GPU is 1.5x to 2.0x faster at equal error.

LLM inference on MLX (Qwen3-8B, 16-bit weights unless said):
- Prefill with a fused rank-48 4x4 level inside the Linear layers: 1.11x to 1.17x.
- Prefill with the rows split between CPU and GPU, no scheme and almost no extra memory: 1.21x to 1.32x.
- Speculative decoding with a 0.6B draft model: 2.3x to 2.7x at decode (1.15x to 1.70x with 4-bit weights).
- Schemes do not help decode: a generation step is one row, and memory bandwidth sets its speed.
- In 16-bit arithmetic the rank-48 level has 4.9x the error of the ordinary product.

Ternary models (BitNet b1.58 2B):
- A hybrid that keeps mlx-lm's packed kernel for decode and unpacks the weights per call for prefill is 5.9x to
  6.2x faster than mlx-lm at prefill, at the same decode speed and with no extra stored weights
  (`fastmm/lowp/mlx_bitnet_prefill.py`).
- With 8-bit activations the products are integer products, and scheme levels with integer passes give them
  bit for bit: 1.04x to 1.13x on one layer call, 2% to 9% on the whole model at 2048 tokens and more
  (`fastmm/lowp/mlx_exact.py`).
- Lookup tables cut the additions of a ternary product 3.6x; trained weights share no more structure than
  shuffled ones (`ternary/README.md`).

Energy and where the time goes (Qwen3-8B, 16-bit weights; joules are the chip's component estimates, the wall
sees about 1.7 times as much):
- A prefill token costs 69 to 119 mJ (2048 to 32768 tokens), a decode token 2.0 J: decode energy is the bytes
  of weights read per token.  A row of a 64-row step costs 90 mJ.
- The linear layers are 92% of prefill time at 2048 tokens and 56% at 32768; attention's two products are the
  rest, and no scheme can pay on them at head dimension 128.
- The rank-48 level saves more energy than time (1.20x against 1.17x at 8192 tokens); the CPU and GPU row split
  saves less (1.17x against 1.28x); both together use the least energy (1.31x).
- Decode: 4-bit weights cut the energy of a token 3.0x; speculative decoding with a 0.6B draft cuts it 2.0x to
  2.2x (16-bit target) and 1.3x to 1.7x (4-bit target); both together 4.8x (2004 to 418 mJ) and 5.4x in time.

The limits of each result (inputs, sizes, what was not run) are stated in `doc/fastmm_plan.md` and in the
READMEs of the parts.

## Requirements

- An Apple silicon Mac with clang and the Accelerate framework; Python 3 with numpy for the kernel generator.
- For `fastmm/rust`: a Rust toolchain (edition 2024); the only dependency is `rayon`.
- For `fastmm/lowp`: a Python environment with `mlx` and `mlx-lm` (the logs are from MLX 0.32.5 and mlx-lm
  0.32.2).  The run scripts call `~/.venvs/mlx-lowp/bin/python`.  Models are not in the repository: the scripts
  read them from `~/models/` (Qwen3-8B-Base, Qwen3-0.6B-Base and their 4-bit conversions,
  microsoft/bitnet-b1.58-2B-4T).
- `fastmm/lowp/pm_levels.py` and `scheme_model.py` read a clone of Perminov's scheme catalog at
  `perminov_cache/repo` (not in the repository; the levels made from it are in `fastmm/schemes/pm/`).

## Quick start

    cd fastmm && make && ./build/test_fmm           # the C library and its tests
    cd fastmm/rust && cargo test --release          # the Rust crate
    ~/.venvs/mlx-lowp/bin/python fastmm/lowp/mlx_exact.py bounds   # exactness bounds of the integer schemes
    fastmm/lowp/run_mlx_bitnet_prefill.sh           # BitNet prefill and decode timings (needs the model)
    make -C energy && energy/build/ioenergy watch 1 # watts of CPU, GPU and memory every second

## Where this came from

The work began in the `matmul/fastmm` and `matmul/ternary` directories of the logic repository
([github.com/gsidebottom/logic](https://github.com/gsidebottom/logic)) and was copied here on 2026-12-08 from
its commit f03ba627 plus the working tree of that day.  Commit hashes cited in the documents up to that date
are logic commits, and paths written there as `matmul/fastmm/...` are `fastmm/...` here.  The benchmark
against FFLAS-FFPACK and the search for new schemes stayed in logic; the scheme collection itself is at
[github.com/gsidebottom/mat_mul](https://github.com/gsidebottom/mat_mul).

## Licence

Apache License 2.0 (`LICENSE`).  The three programs under `dps48/plinopt/data/` are from PLinOpt and keep its
licence, CeCILL-B (`dps48/plinopt/Licence_CeCILL-B_V1-en.txt`).
