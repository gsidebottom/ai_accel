> **Provenance (2026-12-08).**  This plan was copied from the `logic` repository (github.com/gsidebottom/logic,
> commit f03ba627 plus its working tree) when the work moved to `ai_accel`.  Commit hashes dated before
> 2026-12-08 are `logic` commits.  Paths were `matmul/fastmm/...`, `matmul/ternary/...` and `matmul/dps48/...`
> there; here they are `fastmm/...`, `ternary/...` and `dps48/...`.  Entries about the comparison with
> FFLAS-FFPACK refer to `fastmm/ffpack/` and to `doc/matmul_fastmm_vs_fflas.*`, which stayed in `logic`, as did
> the scheme-search work the entries cite under other `matmul/` directories.

# Practical fast matrix multiplication: plan

Started 2026-10-24.  Code and results: `fastmm/` (build with `make`; sweeps
`run_bench.sh`, `run_blocked.sh`, `run_hybrid.sh`, `run_auto.sh`, `run_probes.sh`,
`run_streams.sh`, `run_auto_streams.sh`, `run_neon.sh`, `run_neon2.sh`, `run_pipe.sh`,
`run_auto_pipe.sh`, `run_pipe2.sh`, `run_accuracy.sh`, `run_pad.sh`; results in
`fastmm/results/`).
`bench_fmm -m auto` picks the plan per size and precision from a calibrated cost model
(`auto:g`: the fastest plan whose error grows at most g-fold over the classical GEMM's);
`bench_fmm -n N -p` prints the planner's choices.  The library: `fmm.h` (`fmm_sgemm`,
`fmm_dgemm`, `fmm_calibrate`, `fmm_plan`, `fmm_release`), `build/libfmm.a`.

## Goal

Matrix multiplication that runs faster on real machines.  The time is set by two things,
not by arithmetic operation counts:

- the base-case products, done by a tuned GEMM (here Apple Accelerate, which runs on the
  M4 Pro's SME matrix units at about 3 TFLOP/s in f32 and 0.8 TFLOP/s in f64), and the size
  at which that GEMM is most efficient;
- data movement through the memory hierarchy: how many times the blocks of A, B, C and the
  temporaries travel between main memory, caches and registers.

## Where we stand (2026-10-24, Apple M4 Pro, 64 GB)

Speedup over the best classical variant (one GEMM, or classical done as blocked GEMMs of
n/2, n/4 or n/8 -- Accelerate is sometimes faster on blocks than on one big call), median of
5 interleaved rounds, `results/blocked_2026-10-24.txt`:

| n | precision | Strassen 1 level | 2 levels | 3 levels | Strassen^2 fused | ours fused |
|---|---|---|---|---|---|---|
| 8192 | f32 | 1.16 | 1.24 | 1.04 | 1.30 | **1.34** |
| 8192 | f64 | 1.04 | 1.17 | 1.21 | 1.20 | **1.23** |
| 16384 | f32 | 1.01 | 1.14 | **1.22** | 1.15 | 1.16 |
| 16384 | f64 | 1.13 | 1.24 | **1.38** | 1.25 | 1.28 |

"Fused" means one level done as three streaming passes (L on A, R on B, P on the products):
each pass reads every input block once and writes every output block once, with the
scheme's linear program evaluated per element position in registers.  Recursive Strassen
uses the same fused 2x2 passes at every level.  The big classical f32 GEMM at 16384 is
noisy (2.6-3.1 s across runs), so treat that row as +-10%.

What the numbers say:

1. Fast schemes pay at scale: 16-38% over the best classical variant at n = 8192-16384.
   Below 4096 they lose (block GEMMs are less efficient and the passes do not amortize).
2. Memory passes decide between schemes, not operation counts.  A fused 4x4 level moves
   16 + 48 blocks per side, half the bytes of two Strassen levels; measured 35-40% less pass
   time than two recursive levels.  Our 201 operations against Strassen^2's 165 made no
   measurable difference once fused.
3. Our 48-scheme beats Strassen^2 (fused, 49 products) by 1-3%: the one GEMM it saves.
4. At 16384 three Strassen levels win: 343 products of 2048 save the most multiplication,
   but their passes cost 3x ours.
5. Run one block operation at a time (as most libraries do), our scheme's 201 passes cost
   about 2.5x the fused passes.

Hybrids (`results/hybrid_2026-10-24.txt`, same protocol): the best method at every tested
size and precision uses our 48-scheme.

| n | precision | best method | speedup | runner-up |
|---|---|---|---|---|
| 8192 | f32 | ours, one fused level (48 GEMMs of n/4) | 1.20 | Strassen^2 fused 1.16 |
| 8192 | f64 | ours + one Strassen level below (336 GEMMs of n/8) | 1.28 | ours alone 1.26 |
| 16384 | f32 | ours + one Strassen level below | 1.375 | Strassen^2 + Strassen 1.36, three Strassen levels 1.31 |
| 16384 | f64 | ours, two fused levels (2,304 GEMMs of n/16) | 1.54 | ours + Strassen 1.41, four Strassen levels 1.39 |

The cost model's predictions held: ours + Strassen at 16384 was predicted at 2.06 s (f32)
and 7.51 s (f64), measured 2.062 s and 7.59 s, beating three Strassen levels by 4.9% and 4.3%.
Two levels of ours were predicted slower (1024-sized GEMMs) and were the fastest method in
f64: their passes cost 0.81 s against 1.35 s for four Strassen levels, with 2,304 products
against 2,401.  Error stays at rounding level and grows with depth (f64: 2.2e-14 one level of
ours, 6.3e-14 ours + Strassen, 1.0e-13 two levels of ours vs 1.1e-13 four Strassen levels).

Fused multiply-add (`results/fma_2026-10-24.txt`): no gain on this machine.  The program's 4
halvings each feed 4-5 additions, so `-ffp-contract=fast` fuses nothing; folding every use into
`fma(x, 0.5, y)` turns 4 multiplies into 18 FMLAs but adds 7 negations (NEON has no vector form
of x*s - y), and the passes are bandwidth-bound: identical pass times, identical results (halving
is exact).  FMA would matter for points with many single-use scalings, under a cost model where
scalings fused into additions are free, and once the passes become compute-bound.

Automatic plan choice (`results/auto_2026-10-24.txt`).  A plan is a sequence of fused levels
from the top -- SW (Strassen-Winograd), D48 (ours) -- ending in a GEMM (G), or classical
blocked 2x2 (B2) on its own.  `auto` runs the plan with the smallest predicted time:
cost(n) = min(leaf, passes of a level at n/g + r * cost(n/g)), a dynamic program over the first
level, each leaf GEMM priced by the level it sits in.  The calibration is measured once per
machine and precision (about 75 s for n up to 16384; cached in `results/calib_f32.txt`,
`calib_f64.txt` with the machine, padding and format, remeasured when any differs): one GEMM and
one blocked call at each size, alone, with cold caches; and for each level type and block size,
its three passes and its GEMM time per product, measured together by running the level.

| n | precision | auto's plan | predicted (s) | measured (s) | best classical variant (s) | speedup |
|---|---|---|---|---|---|---|
| 2048 | f32 | G | 0.0052 | 0.0053 | 0.0052 (G) | 1.00 |
| 4096 | f32 | SW/G | 0.041 | 0.045 | 0.048 (G) | 1.06 |
| 8192 | f32 | D48/G | 0.277 | 0.275 | 0.330 (G) | 1.20 |
| 16384 | f32 | SW/D48/G | 2.004 | 1.998 | 2.874 (B2) | 1.44 |
| 2048 | f64 | SW/G | 0.020 | 0.021 | 0.022 (G) | 1.03 |
| 4096 | f64 | D48/G | 0.143 | 0.141 | 0.165 (G) | 1.17 |
| 8192 | f64 | SW/D48/G | 1.033 | 1.007 | 1.380 (G) | 1.37 |
| 16384 | f64 | D48/D48/G | 7.098 | 6.942 | 10.832 (B2) | 1.56 |

At every point auto's plan was the fastest method measured (against the named methods and the
planner's runners-up, medians of 5-9 interleaved rounds; where auto's plan was also run under
its own name, the two medians differ by 0.4-1.4%).  Predictions for the fast plans at
8192-16384 are within 0.3-3%; the 4096 f32 run was slow throughout (classical 13% over its
calibration).  What the planner found:

1. Level order matters.  Strassen on top of ours (SW/D48/G) beats ours on top of Strassen
   (D48/SW/G, our best hand-made hybrid) with the same 336 products: its passes move 9.75 n^2
   elements per side against 12.25 n^2, because the larger expansion (ours writes 3x the data it
   reads, Strassen 1.75x) belongs at the smaller level.  It is the new best at 16384 f32 (1.99 s
   against 2.06 s) and 8192 f64 (1.01 s against 1.05 s).
2. f64 rewards depth and f32 does not: the f64 GEMM keeps its rate down to 1024 (0.81 TFLOP/s
   against 0.82-0.85 at 2048-8192), the f32 GEMM drops below 2048 (3.0 TFLOP/s at 1024, 2.6 at
   512, against 3.2-3.3).  Two levels of ours win only at 16384 f64.
3. A GEMM shorter than about 1 ms takes 13-27% longer called back to back, as inside a plan,
   than called alone (f32 at 512-1024, f64 at 256-512; `bench_fmm -G` times it three ways).  The
   first calibration timed single calls and picked two levels of ours at 8192 f64 (1.144 s)
   where SW/D48/G runs in 1.017 s (`results/auto_2026-10-24_calib1.txt`); pricing each level's
   GEMMs inside the level fixed every miss.

How much of the machine the GEMMs use (`probe_threads.c`, `results/probes_2026-10-24.txt`).
The M4 Pro has one SME matrix unit per cluster (two performance clusters of 5 cores, one
efficiency cluster of 4), shared by the cluster's cores.  Accelerate drives each performance
cluster's unit from one thread, so its GEMM keeps 2-3 cores busy and leaves the rest idle:

| n = 2048 | f32 GFLOP/s | f64 GFLOP/s |
|---|---|---|
| Accelerate's GEMM (as bench_fmm calls it) | 3,295 | 800 |
| one single-threaded GEMM stream | 1,652 | 380 |
| two streams | 3,343 | 782 |
| three streams | 3,631 | 863 |
| NEON fused multiply-add peak, 10 performance cores, registers only | 1,077 | 540 |
| two GEMM streams + 8 NEON threads (GEMM + NEON) | 3,225 + 837 = 4,062 | 725 + 394 = 1,119 |
| Accelerate's GEMM + 12 NEON threads | 1,326 + 1,083 | 566 + 482 |

The GEMMs are bound by the SME units: one stream gets half of Accelerate's rate, two get all
of it.  Three single-threaded streams beat Accelerate's own threading by 10% (f32) and 8% (f64)
-- the efficiency cluster's unit, or better overlap of packing with SME work; not yet separated.
The vector units of the 8 cores left idle could add up to 25% (f32) and 50% (f64) at their
register-only peak.  Oversubscribing the cores collapses the GEMM rate.

GEMM streams (`results/streams_2026-10-24.txt`, `results/auto_streams_2026-10-24.txt`).  The
third stream's gain is not the efficiency cluster: its SME unit is slow (136 GFLOP/s f32, 42
f64 alone), and two performance streams plus one background-priority stream reach only 3,503
(f32) / 813 (f64), against 3,676 / 874 for three normal streams.  The third stream shares a
performance cluster's unit and keeps it busier (one thread leaves it idle while it packs
operands, and between calls).  In a plan, the leaf Gk runs a level's products as k
single-threaded GEMM streams taking products in turn.  Interleaved A/B against one product at a
time with Accelerate's own threading (medians, s):

| n | prec | plan (GEMM size) | G | G2 | G3 | G4 | G6 |
|---|---|---|---|---|---|---|---|
| 4096 | f32 | SW/G (2048) | 0.043 | 0.045 | 0.040 | 0.041 | 0.046 |
| 4096 | f32 | D48/G (1024) | 0.046 | 0.042 | 0.040 | 0.039 | 0.038 |
| 8192 | f32 | D48/G (2048) | 0.280 | 0.275 | 0.255 | 0.266 | 0.289 |
| 16384 | f32 | SW/D48/G (2048) | 2.007 | 2.025 | 1.859 | 1.929 | 2.070 |
| 4096 | f64 | D48/G (1024) | 0.142 | 0.142 | 0.131 | 0.149 | 0.190 |
| 8192 | f64 | SW/D48/G (1024) | 1.007 | 1.023 | 0.966 | 1.103 | 1.353 |
| 16384 | f64 | D48/D48/G (1024) | 7.064 | 7.268 | 6.613 | 7.374 | 8.919 |

Three streams win at most sizes, more streams win for the smallest GEMMs (f32 at 1024, f64 at
512 and below) and lose badly at larger ones (6 streams +26-34% in f64 at 1024).  The
calibration now times each level's products with 0, 3, 4 and 6 streams (about 3 minutes per
precision) and the planner chooses per plan.  Validation, same protocol as above (the best
classical variant from the same run):

| n | precision | auto's plan | predicted (s) | measured (s) | best classical (s) | speedup | best plan without streams (s) |
|---|---|---|---|---|---|---|---|
| 2048 | f32 | G | 0.0052 | 0.0054 | 0.0052 | 1.00 | -- |
| 4096 | f32 | D48/G6 | 0.036 | 0.036 | 0.042 | 1.17 | 0.042 (G) |
| 8192 | f32 | D48/G3 | 0.257 | 0.254 | 0.333 | 1.31 | 0.283 (D48/G) |
| 16384 | f32 | D48/D48/G6 | 1.861 | 1.838 | 2.688 | 1.46 | 1.995 (SW/D48/G) |
| 2048 | f64 | D48/G6 | 0.018 | 0.018 | 0.021 | 1.19 | 0.020 (SW/G) |
| 4096 | f64 | SW/D48/G6 | 0.132 | 0.133 | 0.166 | 1.25 | 0.141 (D48/G) |
| 8192 | f64 | D48/D48/G6 | 0.905 | 0.908 | 1.297 | 1.43 | 1.006 (SW/D48/G) |
| 16384 | f64 | SW/D48/D48/G6 | 6.470 | 6.499 | 11.129 | 1.71 | 6.987 (D48/D48/G) |

Auto's plan was the fastest measured or within 0.6% of it at every point (at 16384 f32
SW/D48/G3 ran 1.830 s, predicted 0.0008 s slower; at 4096 f64 D48/G3 ran 0.132 s), and
predictions are within 0.3-1.3% at 4096-16384.  Streams take 6-14% off the best plans and make
fast multiplication pay from n = 2048 in f64 and 4096 in f32.  Small GEMMs become cheap, so the
planner goes deeper; the price is accuracy: f64 error at 16384 is 2.0e-13 for SW/D48/D48 against
1.0e-13 for D48/D48, and f32 error 5.9e-5 for D48/D48 against 3.3e-5 for SW/D48 (the planner
does not price accuracy yet).

NEON products on the idle cores (negative result; `neon_gemm.h`, `neon_test.c`,
`results/neon_2026-10-24.txt`, `neon_products_2026-10-24.txt`, `neon_whole_2026-10-24.txt`).
The NEON GEMM (GotoBLAS packing, 8 x 8 f32 and 4 x 8 f64 micro-kernels of lane-indexed fused
multiply-adds) runs at 90-93% of one core's register peak (105-109 GFLOP/s f32, 54-55 f64) and
82-87% on 7 cores.  Beside three SME streams it slows the SME units, which share each cluster's
L2: the first loop order (all of A streamed from L2 for every 8-column panel of B) cost them
28-42%; blocking A in L1 cut that to 3-33%.  Steady state, three SME streams plus NEON threads
(GFLOP/s, total against SME alone):

| | + 2 NEON | + 4 NEON | + 7 NEON |
|---|---|---|---|
| f32, n = 1024 | +3% | +6% | +3% |
| f32, n = 2048 | +3% | +3% | 0% |
| f64, n = 1024 | +5% | +2% | 0% |
| f64, n = 2048 | +9% | +14% | +14% |

In plans (leaf GkNj: the level's last j products on 4 NEON threads while k streams take the
rest) the best share gained 1.3-2.7% at the median (8192 f32 D48/G3N2 0.251 s against 0.258;
16384 f64 SW/D48/D48/G6N4 6.390 against 6.477), a wrong share lost up to 40%, and single rounds
varied by 8-10% with core placement, which macOS does not let a program choose.  Not adopted:
NEON is a small part of the machine's matrix throughput (0.7 of 4.3 TFLOP/s f32, 0.33 of 1.2 f64)
and taking it costs the SME units most of what it adds.

Pipelined passes (`probe_overlap.c`, `results/overlap_probe_2026-10-24.txt`,
`results/pipe_2026-10-24.txt`).  A streaming pass beside the SME streams slows them even more
than a NEON GEMM does (GFLOP/s of the streams, pass GB/s):

| | streams alone | + 2 pass threads | + 4 | + 7 |
|---|---|---|---|---|
| f64, blocks 512, 6 streams | 1,003 | 858, 49 GB/s | 714, 79 | 613, 95 |
| f64, blocks 1024, 3 streams | 931 | 681, 49 | 383, 75 | 128, 92 |
| f32, blocks 2048, 3 streams | 3,613 | 3,092, 47 | 2,212, 70 | 617, 90 |

(the pass alone on all 10 cores: 115-122 GB/s).  Hidden behind the GEMMs on 2-4 threads a pass
still costs less than run alone on all cores: at f64 blocks 512 with 2 threads it slows the
streams by 14% while it runs at 49 GB/s, about 35% of its cost alone.  So a level whose products
are themselves levels over GEMM streams can pipeline them (written X+p, p pass threads): while
the streams compute sub-problem q, the pass threads write sub-problem q - 1's result and the
factors of sub-problem q + 1, the scratch below double-buffered.  Interleaved A/B (medians, s):

| n | prec | plan | level by level | +1 | +2 | +3 | +4 |
|---|---|---|---|---|---|---|---|
| 8192 | f32 | SW/D48/G3 | 0.285 | 0.339 | 0.268 | 0.263 | 0.267 |
| 16384 | f32 | D48/D48/G6 | 1.843 | 2.074 | 1.690 | 1.689 | 1.714 |
| 16384 | f32 | SW/D48/G3 | 1.828 | 1.970 | 1.796 | 1.777 | 1.792 |
| 4096 | f64 | SW/D48/G6 | 0.132 | 0.149 | 0.125 | 0.121 | 0.120 |
| 4096 | f64 | D48/D48/G6 | 0.154 | 0.202 | 0.135 | 0.128 | 0.120 |
| 8192 | f64 | D48/D48/G6 | 0.905 | 0.992 | 0.804 | 0.803 | 0.801 |
| 8192 | f64 | SW/D48/G3 | 0.958 | 1.068 | 0.978 | 0.960 | 0.963 |
| 16384 | f64 | SW/D48/D48/G6 (middle level) | 6.444 | 6.999 | 5.769 | 5.758 | 5.726 |

Pipelining takes 8-22% off the plans over 6-stream leaves; one pass thread is too few (the
passes become the critical path) and plans over 3 streams of 1024-blocks in f64 gain nothing
(those streams are the most sensitive to pass traffic, see the probe).  The calibration times a
pipeline of 2 and of 10 synthetic sub-problems per level type, block size, stream count (3, 6)
and pass threads (2, 3, 4): the slope is the steady time per sub-problem, the rest the fill and
drain (2 and 4 sub-problems left a few percent of noise in the slope, which a level of 48
multiplies: one wrong pick at 16384 f32); sub-problems under 1 ms are not pipelined (per-step
dispatch and noisy calibration: one wrong pick at 2048 f64).  Validation
(`results/auto_pipe_2026-10-24.txt`, best classical variant from the same run):

| n | precision | auto's plan | predicted (s) | measured (s) | best classical (s) | speedup | fastest measured |
|---|---|---|---|---|---|---|---|
| 2048 | f32 | G | 0.0052 | 0.0053 | 0.0053 | 1.00 | auto |
| 4096 | f32 | D48/G6 | 0.036 | 0.039 | 0.049 | 1.26 | SW+4/D48/G6 0.037 |
| 8192 | f32 | D48+4/D48/G6 | 0.233 | 0.237 | 0.336 | 1.42 | auto |
| 16384 | f32 | D48+3/D48/G6 | 1.685 | 1.666 | 2.685 | 1.61 | auto |
| 2048 | f64 | D48/G6 | 0.018 | 0.018 | 0.021 | 1.18 | auto |
| 4096 | f64 | D48+4/D48/G6 | 0.120 | 0.121 | 0.164 | 1.36 | auto (tie) |
| 8192 | f64 | D48+3/D48/G6 | 0.799 | 0.805 | 1.370 | 1.70 | D48+4/D48/G6 0.799 |
| 16384 | f64 | SW/D48+3/D48/G6 | 5.721 | 5.751 | 11.204 | 1.95 | SW/D48+4/D48/G6 5.712 |

Predictions are within 0.5-1.8% at 8192-16384.  Auto's plan is the fastest measured or within
0.75% everywhere but 4096 f32, a run 15% slow throughout, where it was 5% behind a plan predicted
0.8% slower; with only 2 and 4 pass threads calibrated the 16384 f32 pick was D48+4/D48/G6 (1.682 s
here), with 3 it is the fastest plan measured.  The classical variants drift between runs (16384
f64: 10.7-11.5 s), so read the speedups as +-5%.  Against the start of the day (one fused level
of ours, 1.34x at 8192 f32 and 1.28x at 16384 f64 over the best classical variant) the
whole-machine plans reach 1.42x and 1.95-2.01x (`results/auto_pipe_2026-10-24_p24.txt`: 2.01x).

The top levels' passes (`results/pipe2_2026-10-24.txt`).  Pipelining hides only the passes of
the level just above the GEMMs; the rest stays sequential: 6-12% of auto's two-level plans
(the top level's first L/R pass and last P pass) and 8% of SW/D48+3/D48/G6 at 16384 f64 (the top
SW passes and the seven middle D48 levels' own passes).  In a two-level plan nothing runs beside
the top passes: the first sub-problem needs all of S and T, and the P pass needs every product,
so hiding them means splitting each pass into output groups that re-read their inputs (estimated
1-2% net; not built).  In a three-level plan the middle level's passes can run in the
background of the neighbouring middle sub-problems' pipelines (written X+/Z+p/Y/Gk: the pass
threads take chunks of sub-problem i - 1's P pass and i + 1's L and R passes when their own are
done and GEMMs still run; the middle scratch double-buffered):

| n | prec | plan | one-level pipeline | two-level |
|---|---|---|---|---|
| 16384 | f64 | SW/D48+4/D48/G6 | 5.727 | 5.594 (-2.3%) |
| 16384 | f64 | SW/D48+3/D48/G6 | 5.742 | 5.649 (-1.6%) |
| 16384 | f64 | D48/D48+4/D48/G6 | 6.007 | 5.936 (-1.2%) |
| 16384 | f32 | SW/D48+4/D48/G6 | 1.711 | 1.713 |
| 16384 | f32 | SW/D48+3/D48/G6 | 1.886 | 1.928 (+2.2%) |
| 8192 | f64 | SW/D48+3/D48/G6 | 0.934 | 0.957 (+2.5%) |

A 2% gain at the one point where a three-level plan wins (SW+/D48+4/D48/G6 at 16384 f64, 5.594
s, the fastest plan measured there); where the pipeline below has little idle pass time the
background passes only add interference.  Not in the planner (it would need two-level pipelines
calibrated, about a minute per precision, for 2% at one size); the plan syntax runs it.

Accuracy budget (`results/accuracy_2026-10-25.txt`).  Fast schemes trade accuracy for speed,
and the deeper plans auto picks double or triple the error of a one-level plan.  A plan's error
(max-norm, relative, against the classical GEMM on uniform random inputs) is well described by
the classical error scale times one factor per fused level, growing like sqrt(n) with the size:
the calibration measures SW/G, D48/G and D48/D48/G at n = 2048 and fits the factors (SW 2.49,
D48 3.39 in f32; 2.51, 3.44 in f64; the order of the levels immaterial, streams and pipelines
leave the arithmetic unchanged).  Predicted against measured, 16384:

| plan | f32 measured | f32 predicted | f64 measured | f64 predicted |
|---|---|---|---|---|
| SW/G | 1.28e-5 | 1.13e-5 | 2.27e-14 | 1.92e-14 |
| D48/G | 1.64e-5 | 1.53e-5 | 3.21e-14 | 2.64e-14 |
| SW/SW/G | 1.85e-5 | 2.80e-5 | 3.82e-14 | 4.83e-14 |
| SW/D48/G | 3.29e-5 | 3.81e-5 | 5.53e-14 | 6.63e-14 |
| D48/D48/G | 5.86e-5 | 5.18e-5 | 1.02e-13 | 9.10e-14 |
| SW/D48/D48/G | 1.08e-4 | 1.29e-4 | 1.98e-13 | 2.28e-13 |

Within 25% across 4096-16384 except two Strassen levels (over-predicted by up to 50%, the safe
side).  In f32 the same errors against an f64 product of the inputs agree with these to 2%, and
the classical f32 GEMM's own error is 1.3-1.6x the model's classical scale (3.0e-6, 4.6e-6,
7.2e-6 at 4096, 8192, 16384), so a growth g is about g / 1.5 times the classical GEMM's actual
error.  `auto:g` (or `FMM_MAX_GROWTH=g`) takes the fastest plan with growth at most g:

| n | prec | auto | auto:16 | auto:8 | auto:2 |
|---|---|---|---|---|---|
| 16384 | f32 | D48+3/D48/G6, 1.79 s, 5.9e-5 | same | D48/G3, 2.16 s, 1.6e-5 | B2, 3.14 s |
| 16384 | f64 | SW/D48+3/D48/G6, 5.79 s, 2.0e-13 | D48/D48/G3, 6.50 s, 1.0e-13 | D48/G3, 7.73 s, 3.2e-14 | B2, 10.68 s |
| 8192 | f64 | D48+3/D48/G6, 0.80 s, 7.3e-14 | same | D48/G3, 1.01 s, 2.2e-14 | G, 1.30 s |

(times from this run, which ran 5-10% slow throughout).  Budgets 4 and 8 pick the same plans:
nothing with growth between one level of ours (3.4) and 8 is faster than it.  One level of ours
keeps a 1.3-1.4x speedup at about a quarter of the deepest plans' error.

Library (`fmm.h`, `fmm.c` + `fmm_impl.h`, `build/libfmm.a`; `test_fmm.c`,
`results/test_fmm_2026-10-25.txt`).  `fmm_sgemm` / `fmm_dgemm(n, A, lda, B, ldb, C, ldc,
max_growth)` compute C = A B for row-major n x n matrices with the planner's choice for this
machine (optionally within an error-growth budget); plans are made once per (n, precision,
budget) and kept, and the workspace is kept between calls until `fmm_release`.  The calibration
cache is `FMM_CALIB_DIR`, default `~/Library/Caches/fmm` (bench_fmm keeps `results/`);
`fmm_calibrate(n, f64)` fills it once per machine.  Any size inside the calibrated range is
planned (below), outside it or without a calibration the classical GEMM runs, so a call is
always correct.  Calls are
serialized (each uses the whole machine).  The benchmark is now a driver on top of the library
(`bench_fmm.c` includes `fmm.c`), so both run the same code.  The test, against Accelerate's
GEMM (median of 3):

| n | f32 plan | speedup | f64 plan | speedup |
|---|---|---|---|---|
| 1000, 3000 | G | 0.99 | G | 1.00 |
| 2048 | G | 0.99 | D48/G6 | 1.18 |
| 4096 | D48/G6 | 1.12 | D48+4/D48/G6 | 1.37 |
| 8192 | D48+4/D48/G6 | 1.39 | D48+3/D48/G6 | 1.72 |
| 4096 in ld 4160 | D48/G6 | 1.06 | D48+4/D48/G6 | 1.33 |
| 8192, budget 4 | D48/G3 | 1.50 | D48/G3 | 1.27 |

All results agree with Accelerate to rounding level (f32 1e-5, f64 1e-13 relative); with an
empty cache every call runs the classical GEMM.  Limits: square matrices, C = A B (no alpha,
beta or transposes).

Sizes that are not powers of two (`results/pad_2026-10-25.txt`, `test_fmm_pad_2026-10-25.txt`).
The cost model interpolates its calibration (log-log between the measured powers of two), and a
plan runs at the smallest size N >= n its levels divide: n rounded up to a multiple of 8 * 2^j,
A and B copied into zeroed N x N matrices and the top-left n x n copied back (priced at 6 N^2
elements of traffic); Accelerate's GEMM needs no alignment (within 5% off multiples of 16-64),
so the padding is at most a few rows.  Against the best classical variant:

| n | f32 plan | speedup | f64 plan | speedup |
|---|---|---|---|---|
| 3000 | D48/G6 | 1.08 | SW+4/D48/G6 | 1.26 |
| 5000 | SW+4/D48/G6 | 1.20 | D48+4/D48/G6 at 5008 | 1.43 |
| 6000 | SW+4/D48/G6 | 1.29 | D48+4/D48/G6 | 1.54 |
| 7000 | SW+4/D48/G6 | 1.36 | D48+4/D48/G6 at 7008 | 1.56 |
| 9000 | D48+4/D48/G6 at 9008 | 1.52 | D48+4/D48/G6 at 9008 | 1.66 |
| 10000 | D48+4/D48/G6 | 1.66 | D48+4/D48/G3 | 1.72 |
| 12000 | D48+4/D48/G6 | 1.55 | SW/D48+4/D48/G6 | 1.79 |

Predictions within 5% at most sizes (8-13% pessimistic at 9000-10000 f64), results correct.

Which rank-48 program (`results/orig315_2026-10-25.txt`; `make build/bench_fmm_orig`,
`build/bench_fmm_acc`, `gen_kernels.py --dps48 PREFIX`).  Our 201-operation point, PLinOpt's
original rational scheme (315 operations) and its accurate variant (284) run at the same speed
as fused passes: totals within 1% (alternating runs, three each); the 315-operation passes take
2-8% longer, about 0.3% of the total, because the passes are bound by memory traffic, not
arithmetic.  They differ in accuracy, at the same speed:

| 8192 | ours, 201 | original, 315 | accurate, 284 |
|---|---|---|---|
| f32, one level (D48/G3) | 1.14e-5 | 5.55e-6 | 5.14e-6 |
| f32, two levels (D48+4/D48/G6) | 4.19e-5 | 8.13e-6 | 6.38e-6 |
| f64, one level | 2.20e-14 | 1.15e-14 | 9.32e-15 |
| f64, two levels | 7.29e-14 | 1.35e-14 | 1.01e-14 |

One level of ours has twice the error of the others and two levels five to seven times: its
error grows by about 3.4 per level, the accurate scheme's by about 1.4.  So for this library
the operation count our search minimized has no value, and the accurate scheme is strictly
better (same speed, a fraction of the error, and under an error budget it admits deeper,
faster plans).  For practice the objective to optimize in the class is the error growth (the
size of the coefficients and of the intermediate sums), not the operation count.

The library's D48 level is the accurate DPS program (2026-10-25; `results/accuracy_accurate_2026-10-25.txt`,
`calib_accurate_2026-10-25.txt`, `test_fmm_accurate_2026-10-25.txt`).  D48 is named for Dumas,
Pernet and Sedoglavic, whose rank-48 scheme (arXiv:2506.13242) every program here belongs to;
the kernels now come from their accurate rational program (PLinOpt's 4x4x4_48_accurate, 284
operations) and the calibration cache records which program it was measured with.  Same plans
and speed as before (16384 f32 D48+3/D48/G6 1.68 s, 8192 f64 D48+4/D48/G6 0.80 s, 16384 f64
SW/D48+4/D48/G6 5.71 s predicted); the error model's factor per D48 level drops from 3.4 to 1.20
(f32) and 1.13 (f64), so under any budget down to 2 the fastest plan qualifies.  Measured at
8192 / 16384 f32 the fastest plans' error against an f64 product, 4.47e-6 / 6.87e-6, is below
the classical f32 GEMM's own (4.61e-6 / 7.23e-6): the products are shorter dot products.  f64
8192: 1.01e-14 (was 7.29e-14).  test_fmm passes (8192 f64 1.70x, 9000 f64 1.73x over Accelerate).

Rust (`rust/`, crate `fmm`; `results/rust_pass_2026-10-25.txt`).  Feasibility of a Rust library
with as little unsafe code as possible: the fused passes in safe Rust (`gen_kernels.py --rust`
emits them from the same programs) over Accelerate's GEMM, whose three FFI declarations
(`cblas_sgemm$NEWLAPACK`, `cblas_dgemm$NEWLAPACK`, `BLASSetThreading`, behind safe wrappers
that check the slices) are the crate's only unsafe code.  The kernels cut every slice to the row
length first, so no bounds checks remain, and take each slice as a separate parameter: Rust tells
the compiler that &mut parameters overlap nothing, which vectorizes the loop as restrict does in
C (slices inside an array argument carry no such promise and the loop stayed scalar).  The D48
left-factor pass, 64 streams:

| pass | safe Rust | C kernel, same threads | C library (GCD) |
|---|---|---|---|
| 8192 f32 | 9.7 ms | 9.6 ms | 9.0 ms |
| 8192 f64 | 19.9 ms | 19.5 ms | 18.4-19.0 ms |
| 16384 f32 | 37.6 ms | 36.5-38.1 ms | 36.2 ms |
| 16384 f64 | 75.2 ms | 76.6 ms | 74.3 ms |

The safe Rust kernel matches the C kernel (within 3%, outputs bit for bit identical); the 1-8% to
the C library is the thread driver (a thread spawned per pass and a fixed split of the rows
against GCD's pool and 64 chunks), not the kernel; a persistent pool with dynamic chunks should
close it, and the passes are about 10% of the run time anyway.  Accuracy is identical by
construction (same operations in the same order; Rust contracts nothing into fused
multiply-adds).

Accuracy measures compared (2026-10-25; `growth.py`, `results/accuracy_exact_2026-10-25.txt`).
Dumas, Pernet and Sedoglavic (arXiv:2603.18699v3; Table 1 of that paper is our D48, PLinOpt's
4x4x4_48_accurate) measure accuracy in two ways.  The first is a worst-case bound from the
[L; R; P] matrices alone: the (p, q)-growth factor
gamma_{p,q} = || ( sum_i ||L_i||_{q*} ||R_i||_{q*} |P_ji| )_j ||_p.  The forward error after l
levels is at most O(gamma^l) ||A||_q ||B||_q u; they favour p = inf, q = 2.  The second is the
max-norm error against the exact product on normal inputs at n = 32-512.

Our measure grew out of the harness's correctness check: the max-norm difference from
Accelerate's classical product in the same precision, relative to max |C|, on uniform inputs.
The accuracy budget fitted a factor per level to it.  `growth.py` computes the growth factors from
the straight-line programs our kernels are generated from, checks each scheme against the matrix
multiplication tensor first, and reproduces the paper's Table 2 exactly for Winograd (our SW: 18 /
8 / 31.241 / 14 in (inf,inf) / (inf,2) / (2,inf) / (2,2)), Strassen, DPS25 rational (288 / 38.16
/ 1032 / 139.9) and Table 1 accurate (148 / 25.46 / 514.9 / 91.21).  Our 201-operation point,
not in the paper, is worst in every norm (399 / 75.85 / 1072 / 225.9; exponent log4 gamma_{inf,2}
3.12 against 2.34).

In f32 against an f64 product of the same inputs (effectively exact; bench_fmm `FMM_EXACT=1`;
`FMM_NORMAL=1` for normal inputs), the error as a multiple of the classical f32 GEMM's own, at 8192:

| scheme | gamma_{inf,2} per 4x | 1 level | 2 levels | 3 levels |
|---|---|---|---|---|
| Table 1 accurate | 25.5 | 0.89 / 0.82 | 0.97 / 0.94 | 1.42 / 1.41 |
| DPS25 rational | 38.2 | 1.02 / 0.92 | 1.51 / 1.53 | 2.93 / 2.92 |
| our 201 | 75.9 | 2.47 / 2.72 | 9.09 / 7.97 | 34.5 / 32.2 |
| Winograd, two binary levels per 4x | 64 | 2.91 / 2.90 | 9.59 / 8.84 | |

The table shows uniform / normal inputs.  At 4096 the picture is the same.  Within each scheme
the classical and Winograd rows are identical across the three builds.

- The ranking is the paper's gamma_{inf,2} ranking, as their Figure 1 found.
- Once the leaves are small, the growth per level tracks gamma_{inf,2} / k^2 to within a factor
  0.76-0.94: 1.47-1.50 measured against 1.59 predicted for Table 1, 1.92-1.93 against 2.39 for
  DPS25, 3.8-4.0 against 4.7 for ours, and 3.1-3.3 against 4.0 for Winograd.  The divisor k^2
  appears because each level splits A and B into k^2 blocks of 1/k^2 of the squared 2-norm.
- On the first levels the leaf GEMM's own error dominates.  One or two levels of Table 1's
  scheme are as accurate as the classical GEMM, or more so (0.82-1.11), because its products are
  4x shorter dot products.

Two consequences:
- Our calibration's measure, the difference from the classical product, includes the classical
  GEMM's own error.  It is right for schemes much worse than classical (ours: 8.3e-6 against
  8.4e-6 exact), but overstates accurate ones by 1.1-1.4x (Table 1 at 8192: 5.14e-6 against
  4.12e-6 for one level, 6.38e-6 against 4.47e-6 for two).  That is the safe side for a
  budget, but too blunt to rank accurate schemes.  In f64 there is no exact reference yet.
- A more accurate scheme pays only at depth (three or more levels, small leaves) or in low
  precision.  At the library's one or two levels in f32, Table 1's scheme is already at
  classical accuracy.

Search for more accurate schemes (2026-10-25; `dps48/gamma/`, `src/bin/gamma48.rs`,
`results/gamma_search_2026-10-25.txt`).  The search space is Table 1's orbit under the De Groot
isotropies (U, V, W) in GL(4)^3, together with the three role assignments of the scheme's cyclic
symmetry.  gamma_{inf,2} treats L and R alike (row 2-norms) and P differently (the max over
outputs), so the role, i.e. which factor set computes the outputs, matters: Table 1's three roles
give 25.456, 32.97 and 28.14, and the published one is already the best.

The objective is minimized from many random starts: a smoothed max and absolute value, BFGS with
continuation, then an exact minimax polish.  It ran first in Python (scipy, 12 processes), then as
the Rust binary `gamma48`.  `gamma48` uses the exact adjoint gradient (checked against finite
differences to 1e-10), runs 240 starts in 8 s against Python's 230-270 s, and finds the same
optima.

- Orthogonal U, V, W keep gamma_2 at its minimum (154.51) and leave V without effect.  The
  minimum there is 16 sqrt2 = 22.627 for the published role and 12 + 8 sqrt2 = 23.31 for the
  others.
- Over the whole orbit, 30,000 starts on Table 1 and 7,200 each on DPS25 and on our 201-operation
  point all reach the same optima: the three schemes share one orbit.  The lowest value,
  21.4073, is found thousands of times and nothing lower ever appears.  At that point one factor
  has singular values (1, 1, s, s) with s = 2(sqrt2 - 1), so the coefficients lie in Q(sqrt2).
  They cannot be dyadic: s enters R and 1/s enters P.
- The dyadic orthogonal sub-orbit was enumerated exhaustively.  The group G of orthogonal 4x4
  matrices with entries in Z[1/2] or Z[1/2]/sqrt2 has 2304 elements (W(F4), plus the 1152
  matrices with entries 0 and +-1/sqrt2), and every (U, V, W) in G^3 gives a dyadic scheme
  after per-term rescaling.  Both growth factors are unchanged by signed permutations on the
  left, so there are 216 distinct points per role.  The 16 sqrt2 point with gamma_{inf,inf} 132
  is the unique best in both factors.

The scheme at that point (`dps48/gamma/g16s2_{L,R,P}.sms`) turned out not to be new.  It is
PLinOpt's `4x4x4_48_accurate_262` (DPS's 262-operation accurate variant, published in PLinOpt on
2026-10-13 and cited for its operation count in arXiv:2609.12027 v2).  `equiv262.py` maps one onto
the other through the input-swapping symmetry (X, Y, Z) -> (Y^T, X^T, Z^T), signed permutations of
U, V, W, and a relabelling and rescaling of the products.  We rediscovered it; to our knowledge its
growth factors and measured accuracy have not been reported, and the paper's Table 1 is still
presented as the accurate variant.  It is exact over Z[1/2], checked exactly
and by PLinOpt's SLPchecker; PLinOpt's programs `slp/g16s2o_*` take 445 operations: 339 additions
and 106 multiplications by 2, 1/2 or 1/4.  Against Table 1: gamma_{inf,2} 22.627 against
25.456, gamma_{inf,inf} 132 against 148, gamma_{2,2} 90.51 against 91.21, and gamma_2 154.51 for
both.  In f32 against an f64 product (4096 and 8192, uniform and normal inputs) its error is
0.74-0.86 of Table 1's at one level, 0.75-0.81 at two and 0.72-0.85 at three.  At the library's
one or two levels that is 0.66-0.83 of the classical f32 GEMM's own error.  Speed is unchanged: alternating runs of the library's plans
(4096 D48/G6, 8192 D48+4/D48/G6) and of single levels, f32 and f64, give 1.000-1.028 of Table 1's
time at the best of three rounds.  The passes are bound by memory traffic, so 445 against 284
operations does not show.

The gamma_{inf,2} optimum itself does not pay.  The 21.407 scheme, with gamma_{inf,inf} 176.6
and constants that round, measures level with Table 1 (0.98-1.01 at three levels).
gamma_{inf,2} alone is not the objective.  What paid was improving gamma_{inf,2} and
gamma_{inf,inf} together while staying dyadic, so that multiplying by the scheme's constants is
exact.

The library's D48 level is now DPS's 262-operation program (2026-10-25, PLinOpt's
`4x4x4_48_accurate_262`; results in `results/calib_262_2026-10-25.txt`,
`test_fmm_262_2026-10-25.txt`, `rust_262_2026-10-25.txt` and `accuracy_262_2026-10-25.txt`).
- The plans and speed are the same.  Predicted: 16384 f32 D48+2/D48/G6 1.68 s, 8192 f64
  D48+4/D48/G6 0.80 s, 16384 f64 SW/D48+4/D48/G6 5.74 s.
- The library plans' error against the exact reference is 0.67-0.81 of the 284-operation
  program's.  At f32 16384 it is 4.6e-6 against 6.3-6.9e-6, 0.64-0.65 of the classical f32 GEMM's
  own error, which was 0.89-0.95.  At f64 8192 it is 6.5e-15, 0.77-0.79 of the classical error.
- The error model's factor per D48 level is now 1.04 (f32) and 1.02 (f64).
- test_fmm is all ok (8192 f64 1.66x, 16384 f64 1.93x over Accelerate), and the Rust crate
  matches C bit for bit (crosscheck 18/18).
- `build/bench_fmm_acc284` keeps the previous program, the paper's Table 1 scheme.

Paper (2026-10-25): `doc/matmul_4x4_rank48_accurate262.tex` / `.pdf`, "The 262-operation <4x4x4:48>
algorithm is also the more accurate one".  Its growth factors are exact in Q(sqrt2) and agree with
PLinOpt's `growthfactor`.  The other rational classes were searched as well: Li-Wang-Hu members
s(2^k), k = -2..3, and Agarwal's scheme.  Their gamma_{inf,2} minima rise from 21.41 (t = 1/4, the
DPS class) through 23.14, 25.17, 27.85, 32.68 to 40.13, with Agarwal's at 39.62, so none reaches
22.63 (`results/gamma_classes_2026-10-25.txt`).

Accuracy campaign (`results/accuracy_campaign_2026-10-25.txt`):
- The setting: f32 and f64, n = 4096 and 8192, uniform and normal inputs, 3-5 seeds.  The f64
  reference is compensated dot products (bench `dd_gemm`).
- The 262 variant's error is 0.75-0.77 of Table 1's on average, 0.62-0.90 per instance, at the same
  speed (0.977-1.007).
- Two dyadic probe points, each worse than Table 1 in one growth factor, still beat Table 1.  The
  measured order of the dyadic schemes is the Q0 order (80, 94, 144, 180).  The Q(sqrt2) point,
  whose constants round, measures like Table 1.

Deep recursion at n = 1024, 1-5 levels down to scalars (`results/accuracy_deep_2026-10-25.txt`):
- The 262/Table 1 ratio falls from 0.80 at one level to 0.72 at five.
- From four levels to five the errors grow 2.60 against 2.78 per level.
- The program matters at depth: the same scheme with 445-operation programs is worse than Table 1.

Why programs differ (2026-10-25; `dps48/gamma/slp_errmodel.py`,
`results/slp_errmodel_2026-10-25.txt`, paper Table 8).  A first-order rounding model of one
level: each addition (and each scaling by a non-power of two) rounds with error proportional to the
exact value; inputs i.i.d., so every intermediate's size, cancellation included, is an exact
second moment.  Program length and rounding-chain length do not explain the measured errors: DPS's
262-operation programs have the longer chains (22 roundings through a level against 18 for our
445), and the probes' direct sums (37, 39) beat our programs.  The P pass does: for
accurate_262, L+R add the same error in both programs (5.74 / 5.61) but P adds 3.09 against 8.22.
Each of DPS's outputs collects 15 roundings of RMS size 0.80 of the output (partial sums cancel
early); each of ours collects 36 (more sharing between outputs) of size 1.39.  Among the four
programs whose schemes amplify leaf errors equally (2 sqrt2), the model's worst-output error orders
the measured errors exactly at three and five levels.  The direct sums' 3/4 multiplications are
negligible (11.14 vs 11.09).  Next: an accuracy-aware program optimizer (the model runs in well
under a second per program).

Optimizer sweep (2026-10-26; `dps48/gamma/optsweep.sh`, `optsweep_score.py`,
`results/optimizer_sweep_2026-10-26.txt`, best programs `gamma/slp/sweep_{dps,ours}_{L,R,P}.slp`):
PLinOpt's optimizer with 1000/5000 loops, -N, -A, and P direct or transposed, on both schemes.
Best complete sets 348 (DPS's scheme) and 409 (ours) vs DPS's published 262 and our 445; -E never
finishes in 120 s.  So the 262 programs did not come from `optimizer` alone (recipe not in the
commit; prune.sh/mirabelle.sh or hand work are candidates).  Direct P optimization gives P
programs with DPS's structure (15 roundings per output, size 0.81-0.88, P error 3.15-3.40 vs
3.09): our 445's bad P pass (8.22) came from the transposition pipeline, not the optimizer.  L+R
still worse (7.05-7.39 vs 5.74); best sets model at 8.95 / 9.96 worst-output vs 12.51 / 7.22.  Not
benchmarked.  Optimizer speed (profile of a single-threaded run: 47% malloc/free, 17% Givaro
ctor/dtor/compare, 12% GMP; RemOneCSE 77% inclusive, its per-CSE transpose 21%): machine-word
field 3.4-4.3x (measured with Modular<int64_t>), dropping the transpose 1.2-1.4x (measured),
distinct thread seeds 1.25x typical / 1.75x worst (20% of 14 threads share a clock seed), loop
reuse <= 1.2x (estimate), -E needs memoization (not a factor); parallel efficiency 57% at 10
threads, 43% at 14, same with machine words.  Scratch builds only, nothing sent upstream.

PLinOpt optimizer speed, as commits (2026-10-26): branch `optimizer-speed` of the fork
github.com/gsidebottom/plinopt (remote `fork` in dps48/plinopt, base upstream main 7c20065;
local only until pushed), one PR-sized commit per item, each verified byte-identical with `-s 1`
where it should be, SLPchecker on every program, upstream's bin/FDT.sh (its own failures are
clock-random, 0-5 of ~1860):
1. 193fb48 one generator per thread, reseeded per random loop from a global seed; `-s #` fixes
   it; ties broken by lowest loop index; compacter reseeded -- output byte-identical across runs
   and OMP_NUM_THREADS = 1, 3, 5, 14 (item 3: a mean 20% of 14 clock-seeded threads repeated
   another's draws).
2. 965b0ed RemOneCSE without the per-CSE transpose: L 1.50 -> 1.06 s, R 3.08 -> 2.33, P 2.83 ->
   2.38 (-O 200, single thread, best of 3).
3. 3297fb1 OneSub returns false when exhausted (no redundant rebuild): 2-3%.
4. a6b3eaa RemOneCSE direct row test + incremental pair-map updates: 1.29x / 1.48x / 1.69x;
   cumulative over upstream 1.79x / 1.91x / 1.99x.
5. f54f80f `-Q`: search over Modular<int64_t> (p = 4294967291), constants lifted by rational
   reconstruction (int64 Euclid, per-thread cache), program checked over Q, fallback to the
   rational search: 3.9x / 4.4x / 4.8x over commit 4, 7.1x / 8.7x / 9.7x over upstream; 207/207
   data files correct, 4 fall back (DPS-integral/intermediate 2x2x2 schemes, big coefficients);
   FDT gains a -Q pipeline.  (First version was 4-7x SLOWER: a 46k-iteration bound loop and GMP
   rationals in every Fabs/Fsign; fixed before committing.)
6. 87002e8 memoized exhaustive search `-E` with budget `-B` (canonical state key = temporaries' linear
   forms over the inputs; replay of the best choices): same optima as the old -E where it finishes;
   3x4x7_63_rational_L 72 additions vs 84 from -O 1000 (old -E never finishes); on the 48x16
   <4x4x4:48> matrices no better than random restarts (see the commit message).
Harness: dps48/plinopt_dev/{build.sh,bench.sh}; results/plinopt_optimizer_speed_2026-10-26.txt.

Realized-program accuracy search (2026-10-26; `src/bin/slpopt.rs`: the rounding model in Rust,
validated digit for digit against slp_errmodel.py; programs as DAGs; `score`, `search` (simulated
annealing over form-preserving moves, `--check`), `construct` (greedy model-scored CSE)).  Headroom
for accurate_262's scheme (DPS's programs model at worst 7.22): PLinOpt's random programs
(`optimizer -Q -D -O 1 -s k`, 3000 per matrix, scored with the other two fixed) give R 6.56, L
7.27 (one program), P 7.22; other PLinOpt methods no better; greedy construction worse; annealing
barely moves from good starts.  Candidate opt1 = DPS's L + polished sampled R + greedy P
(`gamma/slp/opt1_*`), modelled 6.47.  MEASURED (campaign_var.sh / summarize_var.py,
results/accuracy_opt1_*, accuracy_deep_opt1_*, speed_opt1_*, opt1_summary_2026-10-26.txt): ratios
to accurate_262 1.001 / 1.007 / 1.014 at 1-3 levels (n = 4096, 8192; within the seed spread
0.82-1.15), 0.95 at 4-5 levels (n = 1024), speed 0.97-1.01.  So a 10% smaller modelled pass error
is invisible where the leaf GEMMs' error dominates and worth ~5% at depth: for this scheme the
program lever is nearly exhausted; a measurable gain needs a scheme with lower leaf amplification
(amp 2.83 = 2 sqrt2 is the scheme's) or a change at the precision level (compensated passes, at a
time cost).

Scheme-level lever, option 1 (2026-10-26): (a) all 648 dyadic orthogonal points scored by the
realized model with greedy programs (`dyadic_points.py`, `slpopt realized`,
results/dyadic_points_realized_2026-10-26.txt): amp takes five values, min 2 sqrt2 at 342 points
incl. accurate_262's; realized pass error 6.7-8.6, accurate_262's point 6.96, lowest 6.73 (probe
B's family) -- not measurable with equal amp; (b) ampwalk.py (SA over non-orthogonal dyadic
isotropies) and ampmin.py (continuous BFGS, 12 starts) both stay at 2.8284 = 2 sqrt2 at orthogonal
points (results/amp_floor_2026-10-26.txt): 2 sqrt2 is the orbit's minimum amplification.  The
Q(sqrt2) gamma_{inf,2} minimum has amp 3.14 (lower gamma != lower amp).  Conclusion: inside
accurate_262's orbit no scheme beats it on the dominant term; the other known orbits are
worse on it too (ampmin.py over dps48/classes/, results/amp_classes_2026-10-26.txt: LWH
s(1/4) = the DPS class 2.83, s(1/2) 3.00, s(1) 3.54, s(2) 4.50, s(4) 6.01, s(8) 8.25, Agarwal
5.80).  What remains is the precision level: compensated passes at a time cost, or
low-precision targets where the pass error is a larger share.

Off the known orbits (2026-10-26; `ampvariety.py`, `inspect_point.py`,
results/amp_variety_2026-10-26.txt): the amplification minimized over the whole variety of rank-48
decompositions (soft max + penalty on the Brent equations, L-BFGS, analytic gradients).  From
accurate_262 perturbed by 0.02-1.0 of the coefficient size (16 starts) every run returns to
2.8284 with all 16 outputs equal, at generic points of the orthogonal sub-orbit (gamma_2 154.51,
dense irrational coefficients); from LWH s(1/2) it descends off that orbit to the same 2.8284;
from Agarwal's scheme the penalty balance failed (large coefficients), inconclusive.  So 2 sqrt2
is a local minimum of the variety around everything we can reach, not only of the orbit: option
1 (a scheme with lower leaf amplification) finds nothing, and the realized-program target can
only move through the passes' arithmetic.

f64 PASSES ON THE f32 PATH (2026-10-26, 2f31dc1; FMM_F64PASS=1): gen_kernels.py emits
dps48_{L,R,P}_fd (float blocks, double arithmetic), fmm_impl.h selects them for D48 levels of
the float instantiation when the switch is set.  MEASURED (campaign_f64pass.sh, results/
accuracy_f64pass_*, accuracy_deep_f64pass_*, speed_f64pass_*, f64pass_summary_2026-10-26.txt),
error ratio to the f32 passes: main campaign (n = 4096, 8192) 0.987 / 1.015 / 0.977 at 1-3
levels (a tie, as predicted: leaf error dominates); deep n = 1024: 0.974 / 0.962 / 0.849 / 0.721
/ 0.639 at 1-5 levels (f32 error/classical 9.79 -> 6.25 at five levels); speed 1.000-1.017 at
4096/8192 (D48/G, D48/G6, D48+4/D48/G6), 1.057 on D48+2/D48/G6 at 16384, 1.000 on D48/G there.
The first realized change that lowers Figure 2's line: the model's floor is the GEMM interface
roundings (worst 4.1 vs 7.2), and the measured 36% at five levels is in line with that.
Open: make it the default (costs <= 2% below 16384; the 16384 deep plan pays 6%); add the switch
to the Rust port; the paper.

SEDOGLAVIC'S QUESTIONS (2026-10-26, on the pushed draft 4657bfe): what the "rounding-chain
factor" is, and the gamma_{inf,2} = 21.4073 decomposition.  (1) Q0 is PLinOpt's own combinatorial
factor (growthfactor): a term count, not a chain length; Section 2.1 had been corrected (e329ca1)
but the name survived in the abstract and introduction, now "PLinOpt's combinatorial factor".
(2) The point was public but unnamed in the paper: slp/g214d_{L,R,P}.slp (the measured direct
sums, rounded constants) and rs_table1_r{1,2}.txt (line 1: the search's (U, V, W) that reach it
from accurate in roles 1 and 2).  `exact_q214.py` snaps g214d to a + b sqrt2, a, b in Z/4 (unique;
residuals <= 1.2e-8), checks the Brent equations exactly in Q(sqrt2) and writes
g214_exact_{L,R,P}.txt ("row col a b") and the listing g214_exact.txt: L 304 x +-1/2; R 192 x
+-1/2, 192 x +-(sqrt2 - 1); P 80 x +-1/2, 40 x +-1, 24 x +-2, 16 x +-(1 + sqrt2)/4, 56 x
+-(1 + sqrt2)/2, 24 x +-(1 + sqrt2).  Every |R_i|^2 = 13 - 8 sqrt2 and every |L_i|^2 is rational,
so gamma_{inf,2}(j) = (8 + 6 sqrt2) sqrt(13 - 8 sqrt2) = 2 sqrt(58 + 40 sqrt2) = 21.40734 on all
16 outputs (degree 4 over Q; the search's 21.4073438 is its tolerance), gamma_{inf,inf} = 120 +
40 sqrt2 = 176.57; gamma_{2,inf} 583.75, gamma_{2,2} 85.63, gamma_2 157.25, Q0 146, amp 3.135:
Table 1's row and Section 8.2's 3.14.  Paper: Section 4.2 gives the exact point; Section 8.2
says amp_j is the root-sum-square counterpart of gamma_{inf,2}'s per-output sum (the 21.41
point minimizes the sum, 21.41 vs 22.63, not the root-sum-square, 3.14 vs 2.83, which is why the
smallest growth factor did not measure best); the Data section names the files.

Q0 CORRECTED AND THE EQUATIONS NUMBERED (2026-10-27).  Sedoglavic's second message answered
Greg's question on how accurate_262 was found (accurate = the orbit's gamma_2 minimum, unique
modulo orthogonal isotropies by their convexity result, found numerically with pymanopt over the
quotient of GL_4 by the orthogonal group, DPS26b Lemma 27; then Touko Ursin explored Hadamard
matrices to lower gamma_{inf,2}) and asked for numbered equations, pointing at "section 2.1,
unnumbered equation" (the growth-factor bound).  Locating it exposed a real error: DPS define
Q0 = max_j(nnz(P_j) + max_{i: p_ji != 0}(nnz(L_i) + nnz(R_i))) (ISSAC 2024 Th. 12, JSC 2026
Th. 18, after Ballard et al. 2016 Def. 1; their ISSAC table has Winograd 10, Strassen 8, their
accurate 2x2 variant 15), but PLinOpt's growthfactor (include/plinopt_norms.inl, cf85c3f May
2026, unchanged at 7c20065) computes the PRODUCT nnz(L_i) nnz(R_i) + nnz(P_j) and prints
13/8/23 -- and the paper's Q0 column, Sections 1, 2.1, 3, 5.2, 7 and the Oct 27 reply to
Alexandre had copied the tool's numbers (80/180/152/101/146, probes 144/94) and called them DPS's
Q0.  Fixed: Section 2.1 defines Q0 as DPS do (eq. 3), says what it counts (Q0 - 3 additions and
one multiplication feeding the worst output), and names the tool's quantity the term count T0
(eq. 4) with the Winograd discrepancy stated; Table 1 and Table 5 (paper_acc262.py FACT
constants, regenerated, only that column changed): Winograd 10, Strassen 8, DPS-accurate 15,
rational 48, accurate 46, accurate_262 34 (still the smallest, bold kept), Q(sqrt2) point 42,
201 38, probe A 40, probe B 46.  Section 7 now says Q0 does NOT order the dyadic schemes'
measured errors (34, 46, 40, 46) while T0 does (80, 94, 144, 180) on those four points.
Every display equation is numbered, (1)-(12): bilinear identity, gamma_{p,q}, Q0, T0, the
isotropy action, its matrix form, the trace form, Q_{U,V,W}, product 32's B side, the adjoints,
the exact gamma_{inf,2}, amp_j.  Citations: the growth factor is DPS26b Def. 11 (Th. 18 is
the error bound); Ballard et al. 2016 added; Sedoglavic26b (27 Oct) cited in the introduction's
provenance paragraph, Section 4.2 and the acknowledgments.  20 pages.  Still to do: tell
Alexandre the Oct 27 reply's point 1 was wrong (it attributed the product formula to him);
tell Dumas the one-line fix (norm0(L[i]) + norm0(R[i])), e.g. with the optimizer-speed letter.

3x3 ACCURACY SCREEN (2026-10-27/28; `matmul/gamma3/`, README there).  Greg asked whether the
17,376 rank-23 3x3 classes of the HKS database can give a level that is fast AND more accurate
than accurate_262.  No.  `screen3.py` scores every class in all three roles at its stored +-1
representative (`db3_gamma.csv`): the best gamma_{inf,2} is 13.11 (69 classes; exponent log_3 =
2.342 against accurate_262's log_4 = 2.250, so no class under the parity threshold 11.84), the
best amp 2.693 (exponent 1.033 against 0.750; threshold 1.974, none under), gamma_2 59.1
(Smirnov's class; 3.713 against 3.636, none under).  Only the inf,inf and 2,2 norms, which the
measurements do not track, favor the sparse +-1 schemes (29 and 29.2: exponents 3.065 and 3.072
against 3.522 and 3.250), and Q0 is 12-19 (median 15) against 34.  Our i19 class sits at 20.74 /
4.15 / Q0 17.  `orbit3.py` minimizes gamma_{inf,2}, amp and gamma_2 over GL_3^3 (L-BFGS, 27
parameters, smoothed maxima, 8 starts, every role) for the 124 classes in the top-40 union
(`orbit3_minima.csv`, `.log`): gamma_{inf,2} 10.06-11.69 (best i107w191c34ef, exponent 2.102;
all 124 under 11.84), amp 1.78-2.06 (119 under 1.974), gamma_2 49.3-56.8 (115 under 54.3);
Smirnov 11.01 / 1.85 / 51.6, i19 11.13 / 1.84 / 50.6: the floor is within 15% for every class.
But every minimizer is a dense irrational point (a factor keeps 71-207 of its 207 entries nonzero,
mean 192; a point has 198-585 distinct coefficients, mean 489: the CSV's nnz/distinct fields; the
local minima vary between runs by up to 0.28 in gamma_{inf,2} without moving any count), as
DPS's gamma_2 minima are for Laderman and Smirnov, and the Hadamard route to an exact point is closed in three dimensions (a 3x3
orthogonal matrix over Z[1/2] is a signed permutation: a^2 + b^2 + c^2 = 4^k forces a, b, c
even).  At equal product saving (1.794 3x3 levels per 4x4 level) the excess growth over the
classical algorithm, (gamma/3)^1.794 against 22.63/4, needs gamma_{inf,2} <= 7.88,
gamma_{inf,inf} <= 21.1, amp <= 1.55: unmet even by the continuous minima (1.3-1.5x short).
Speed (`cost3.py`, the fused-pass model at 8192 f32 without streams or pipelines): one 4x4 level
16.8% off the GEMM, two 10.8%; one 3x3 level 7.5%, two 1.4%, three -35.6%; 4x4 then 3x3 5.9%,
3x3 then 4x4 7.8%: a 3x3 level moves 32 blocks per 23 products against 64 per 48.  Where 3x3
could pay: packing-fused implementations (item 4; the +-1 schemes have 139-186 nonzeros over the
three factors against accurate_262's 696), sizes 3^k m, and the bounds' Q0.  Open: a discrete
search over dyadic isotropies GL(3, Z[1/2])^3 for exact points below the representatives,
bounded by the continuous minima; it could only lower a 3x3 level's error for the 3^k m sizes,
not make one competitive.

PLINOPT PULL REQUESTS OPENED (2026-10-28).  Dumas answered the Oct 27 letter the same day: he
wants all six speed-ups upstream, one PR at a time so he can review and merge incrementally, the
portability PR too, and any renames or README changes we find useful.  Two PRs are open on
jgdumas/plinopt, both from the fork (github.com/gsidebottom/plinopt), both on upstream main
7c20065.  (1) #26 `macos-build` (b2f21c0): a plain `make` on macOS failed for four reasons --
Apple clang defaults to C++14 (the headers use CTAD and std::gcd), has no -fopenmp (libomp's
-Xpreprocessor -fopenmp and -lomp), rejects givaro's std::make_signed specialization in
recint/rrint.h (-Winvalid-specialization), and size_t is unsigned long there, distinct from
uint64_t, so size_t arguments were ambiguous against Givaro's int32/uint32/int64/uint64 overloads
(pow(Integer, size_t) in MMchecker and orbiter, size_t(Integer) and QField::init(Rational&,
size_t) in plinopt_sparsify.inl, Integer(size_t) in dependency.cpp); libc++ also needs an explicit
<sstream> in plinopt_polynomial.h, /bin/bash 3.2 has no |& (GDT.sh, mirabelle.sh, prune.sh), and,
on any platform, ALTchecker.sh ran compacter from the PATH instead of bin/, so make check's
altcheck failed in a plain checkout.  Makefile: -std=c++17; on Darwin the libomp flags via brew
--prefix libomp (make LIBOMP=... overrides); with clang -Wno-invalid-specialization; casts
through uint64_t (= size_t on Linux, so no change there); README gets the macOS requirements.
Verified: make builds all 17 programs from clean; every target of make check passes (GDT.sh
149/149, FDT.sh 1866/1872).  (2) #27 `optimizer-seed` (29d1aad = 193fb48, the seeding commit,
alone on 7c20065): with -s 1 the output is byte-identical across OMP_NUM_THREADS 1/3/5/14 on
accurate_262 L, R and g16s2 P (SLPchecker passes); make check passes every target, FDT.sh
1869/1872 -- tested on a local branch combining #26 and the commit, the PR branch being the
commit alone.  FDT.sh's residual failures are all in the optimizer | compacter | SLPchecker
pipelines, differ between runs, and do NOT reproduce when their seed is replayed (-s 87 failed
once in 300 seeds on 2o2o4_5_Toom3_L, then passed three replays; -s 195 likewise without the
compacter): an upstream nondeterminism, present on main, not touched by these PRs, worth
reporting to Dumas once understood.  Next: when #27 is merged, rebase 965b0ed (no per-CSE
transpose) onto the new main and open PR 2, then 3297fb1, a6b3eaa, f54f80f (-Q), 87002e8
(-E/-B), one at a time, each re-verified (build, bin/FDT.sh, byte-identity under -s 1 for 2-4);
the growthfactor Q0 fix (norm0(L[i]) + norm0(R[i]) instead of the product) as its own small PR,
with the explanation of DPS's definition.  Worktrees: the session scratchpad holds plinopt_macos
(macos-build), plinopt_seed (optimizer-seed) and plinopt_seedtest (test branch), registered in
dps48/plinopt (`git worktree prune` once the scratchpad is gone); the PR texts are in the
PRs themselves.  The letter is doc/letters/letter_dumas_optimizer_speed_2026-10-27.md (git-ignored).

5x5 SCREEN (2026-10-28; `matmul/gamma5/`, README there).  Greg asked whether 5x5 schemes can give
a fast and more accurate level than accurate_262.  No.  Both known rank-93 classes are on disk
(the Hell's Bells backup, matmul/out/scratch_backup_2026-10-22): Moosbauer-Poole(-Kemper)'s and
AlphaEvolve's, both +-1 (AlphaEvolve's converted to PLinOpt form in gamma5/slp/ae93, SLPchecker
and MMchecker pass).  Accuracy: at equal product saving (0.973 5x5 levels per 4x4 level) a 5x5
scheme needs gamma_{inf,2} <= 29.7, gamma_{inf,inf} <= 182, amp <= 3.26.  The representatives
sit at 94-112 / 413-555 / 10.2-11.8, where DPS's +-1-type points of the 4x4 orbit sit (76-98
and 9.5-12.0), which their construction brought down 3.4-4.3x.  The continuous orbit minima
(orbit5.py, L-BFGS over GL_5^3, 24 starts; the code reproduces the 4x4 orbit's known 21.41 /
2.828 / 154.51 from DPS's accurate point): AE93 gamma_{inf,2} 26.6, amp 3.160, gamma_2 295.9;
MPK93 35.5 / 3.795 / 349.8 -- but at different points: the best point meeting both thresholds
at once (orbit5b.py, joint objective) is 4-5% above them for AE93 and 33% for MPK93, and every
minimizer is dense irrational (1400-2320 of 2325 entries nonzero per factor), so no exact point
can beat accurate_262.  The Hadamard route exists in five dimensions (352 and 2912 unordered
dyadic orthogonal row sets at denominators 2 and 4, against 32 signed permutations) but is
moot.  Speed: the model puts one 5x5:93 level at 15.9% off the GEMM against the 4x4's 16.8%
(118 blocks of n/5 per level against 64 of n/4).  Measured (a copy of the library with grid 5 /
rank 93 in the D48 slot, N_E 6400, pointer tables widened -- gamma5/fastmm93.patch;
AlphaEvolve's direct-sum kernels; results/fmm93_speed_2026-10-28.txt): the GEMM part equals
the 4x4 level's (0.495 vs 0.510 s at 10240 f32) but the passes take 1.7-2.3x longer for 1.18x
the traffic, i.e. 118 streams run at 50-70% of the 64-stream bandwidth; one level is 2-5%
slower at 10240 and 8-26% at 5120, the planner's best plans 17-22% slower (it avoids the 5x5
level at 5120 f32).  Verdict: no, on both counts; the only follow-up with value, grouping the
passes of many-stream levels, would chase parity.

SUB-SCHEME COMBINATIONS (2026-10-28; `matmul/levels/`, README there).  Greg asked whether a fast
and accurate multiplication can be pieced together from the best-fitting square and rectangular
sub-schemes.  In the fused-pass library a plan already is such a combination (one scheme per
level on the current (M, K, N) sub-problem, a GEMM at the leaf), so the question is the menu.
`levels.py` scores all 70 schemes on disk (AlphaEvolve's 15 shapes, Kauers-Wood's and Kemper's
29 rectangular ones, PLinOpt's small and rectangular ones with DPS's accurate variants,
Kronecker composites) by saving r/(g1 g2 g3), pass streams g1g2+r / g2g3+r / g1g3+r, pass
traffic 3 + r sum 1/(gi gj) (n^2 words) and amp / gamma_{inf,2} normalized to the shape's
classical algorithm per 4x4-equivalent saving.  Everything larger than 4x4 needs 110-225
streams per pass and has 8-100x the classical amplification at its published points;
Kronecker products add nothing (a composite keeps its pieces' per-saving amplification and
multiplies their streams, so it is never better than the levels run one after the other).  The
one winner: DPS's accurate <3x3x6:40> cycled 336 -> 363 -> 633, which returns to a square
problem after three levels (dividing by 54): saving 0.741 against 0.75, traffic 11.89 against
12 n^2, streams 49-58 (under 64), amplification per 4x4-equivalent saving 2.28 / 2.45 / 2.28
against accurate_262's 2.83 at DPS's published points (gamma_{inf,2} 6.16 / 5.13 / 6.16 against
5.66).  Orbit floors under GL_3 x GL_3 x GL_6 (`orbit_rect.py`): amp ratio 2.242 for every
orientation (2.17 per 4x4-equivalent saving), DPS's 3x3x6 point 5% above it, their 3x6x3 point
14% above (and 41% above that orientation's gamma_{inf,2} floor 3.90); the class's gamma_2
minimum is DPS's point (104.09); the +-1 Smirnov point of the class reaches the same floors.
Cost model (`cost_rect.py`): 336/G 17.8% off the GEMM against D48/G 16.8%, 336/363/G 13.9%
against 10.8%, SW/336/G 15.3% against 14.3%.  Accelerate on the rectangular leaves at equal
flops: within 5% of the square GEMM at one level, 13% ahead after two (larger leaves).  What it
takes: rectangular levels in the library -- block shapes per operand, a planner over (M, K, N)
instead of n, three level types, DPS's three programs through gen_kernels.py -- i.e. plan item
7's "rectangular shapes", a few days on the C library (Rust after), then speed and error
measured against the D48 plans as for the 5x5.  Caveats: amp predicted the measured errors
only among 4x4 variants so far; the per-level error factor is measured once implemented; a
better exact 3x6x3 point (DPS's is 14% above the amp floor) is worth a dyadic search first.

RECTANGULAR LEVELS IMPLEMENTED (2026-10-28, 8af71bd; results/r336_campaign_2026-10-28.txt).  Greg
said "go ahead and do what it would take", and asked about Perminov's catalogue
(dronperminov/FastMatrixMultiplication, 680 shapes up to 16x16x16, the clone in
perminov_cache): its ranks confirm that only <3x3x6:40>, <4x4x4:48> and <3x4x6:54> save a
quarter of the products within 80 streams per pass, so the 3x3x6 cycle is the one target.  The
library (fmm.c, fmm_impl.h) now tracks the shape (m x k)(k x n) of every level's products: a
level is {g1, g2, g3, r}, A blocks are m/g1 x k/g2, B blocks k/g2 x n/g3, C blocks m/g1 x n/g3,
the scratch is per operand shape, passes take rows and columns (the generated kernels already
looped rows over `m` columns), GEMM streams and both pipelines carry the three block shapes, the
calibration is keyed by (kind, shape) (format 5, calib5_{f32,f64}.txt; square shapes
interpolate, rectangular ones must be measured), the error model measures six plans at N_E =
2304 (16, 3 and 6 divide it), the padding candidates are multiples of 2^a 3^b.  DPS's accurate
<3x3x6:40> and its 3x6x3 and 6x3x3 transposes are the levels R336, R363, R633 (schemes/r*_*.slp:
direct sums from PLinOpt's sms, nine SLPchecker passes; coefficients 1, 1/2, 1/4), with the f64
passes of the f32 path too; the planner's menu is SW, D48, R336, R363, R633.  Correct at 3456 in
all plans incl. pipelined ones (f32 3.0-3.9e-6, f64 5-7e-15); the 4x4 plans unchanged (10240
f32 D48/G 0.553 vs 0.543 s this morning, identical errors); test_fmm all ok with the new cache.
Calibrated at 13824 (f32 408 entries, 13 min; f64 ~12 min) and timed at 6912 and 13824, five
reps, FMM_EXACT for f32 (err64 against the f64 product):
  f32 6912: classical 0.195 s (err64 3.85e-6); D48/G 0.154 (2.81e-6); R336/G 0.171 (2.25e-6, 20%
  less error, 11% slower: its L pass 0.010 vs 0.006 s); SW+3/D48/G6 0.143 (auto); D48+4/D48/G6
  0.147; R336/R363/G 0.266; SW/R336/G 0.197.
  f32 13824: classical 1.572 (6.40e-6); D48/G 1.253 (4.16e-6); R336/G 1.253 (3.93e-6: a speed
  tie with 6% less error); auto = R363+3/D48/G6 0.936 (3.34e-6) against the old family's best
  D48+4/D48/G6 0.946 (1.1% faster, and less error); R336/R363/G 1.315; SW/D48/G 1.150;
  SW/R336/G 1.253.
  f64 6912: classical 0.774; D48/G 0.614 (7.8e-15); R336/G 0.610 (7.4e-15); auto = R363+3/D48/G6
  0.464 (1.662x) against D48+4/D48/G6 0.480 and the old family's best D48+2/D48/G6 (predicted
  0.4605 vs 0.4568, 0.8%).
  f64 13824: classical 6.219; D48/G 4.996 (1.40e-14); R336/G 4.897 (1.22e-14, 2% faster, 13% less
  error); auto = SW/R363+3/D48/G6 3.348 (1.950x) against D48+4/D48/G6 3.710 and the predicted old
  best SW/D48+2/D48/G6 3.3153 vs 3.2895 (0.8%); R336/R363/G 3.959.
So: as a single level the 3x3x6 scheme ties the 4x4 in time at 13824 (slower at 6912: its passes
cost more than the traffic model says, 0.092 vs 0.070 s at 13824 f32 for 0.99x the words, the R
and P programs being 18 operations per output as direct sums) and is 6-20% more accurate; the
planner's new best plans put an R363 level on top of D48 and gain 0.8-1.2% over the old family
at 13824 and at 6912 f64 with less error; the R336/R363 cycle alone trails D48/D48 at these
sizes.  The error model's factors per level (f32, N_E 2304): SW 1.09, D48 0.91, R336 0.72, R363
0.75, R633 0.72.  Next: PLinOpt-optimized programs for the R passes (schemes/opt, from the fork's
optimizer: L 152 -> 59 additions, R 344+384 -> 117+22, P 366+384 -> 148+18.  RETRACTED the
same day: these runs used the upstream worktree's optimizer, which has neither -s nor -Q, so
the programs are upstream's unseeded randomized search at -O 500 (valid, SLPchecker-checked,
but not reproducible bit for bit), and the one empty output was that binary misreading the
unknown options, not a -Q bug: the fork's `optimizer -s 1 -Q -O 500` gives nine correct
programs of the same size, L 58, R 121+25, P 152+21 for 3x3x6).  Measured on the same fixed plans
(results/r336_opt_vs_direct_2026-10-28.txt): the optimized programs cut the R passes by a
quarter (13824 f32 R336/G passes 0.098 -> 0.073 s, f64 0.179 -> 0.136) with the error unchanged
(err64 3.93e-6 -> 3.80e-6; R336/R363/G 3.21 -> 3.34e-6), so plans gain 1-7%: 13824 f64
R336/R363/G 3.971 -> 3.694 s, SW/R363+3/D48/G6 3.349 -> 3.240, R363+3/D48/G6 3.514 -> 3.435; f32
13824 R363+3/D48/G6 0.938 -> 0.927; 6912 f32 R363+3/D48/G6 0.168 -> 0.159, f64 0.466 -> 0.449.
They are now the default kernels (schemes/opt; build/bench_fmm_rdirect keeps the direct sums).
Recalibrated and rerun on them (results/r336_campaign2_2026-10-28.txt): the planner's best plans
are 3x3x6-family plans at every size from 1728 up, and they beat the old family's best in both
time and error -- 13824 f32: auto = R363+4/R363/G6 0.907 s (1.73x over the GEMM's 1.565) with
err64 2.46e-6, against D48+4/D48/G6 0.946 s and about 4.2e-6 (4% faster, 40% less error); 6912
f32: R363+4/D48/G6 0.141 s, err64 2.26e-6, against SW+3/D48/G6 0.143 (5.00e-6) and D48+4/D48/G6
0.147 (4.32e-6); 6912 f64: R363+3/R633/G6 0.451 s (1.71x) against D48+4/D48/G6 0.480; 13824
f64: SW/R363+3/R633/G6 3.251 s (1.91x) against D48+4/D48/G6 3.710 and the old family's predicted
best SW/D48+2/D48/G6 3.315.  One level: R336/G 1.244 vs D48/G 1.255 s at 13824 f32 (err64
3.80e-6 vs 4.16e-6), 4.946 vs 4.970 at f64; at 6912 f32 D48/G keeps a 6% lead (0.154 vs 0.164).
The planner's top six at 13824 f32 are all R plans (R363+4/R363/G6 0.9094 predicted,
R363+3/D48/G6 0.9103, R363+4/R336/G6 0.9141, ...), at 3456 f32 R363/G6 beats D48/G6 (0.0208 vs
0.0214), and test_fmm (all ok) picks R363/G6 at 3456, R363+4/D48/G6 at 6912 f32 and
R363+3/R633/G6 at 6912 f64 (1.70x over Accelerate) while sizes 3 does not divide (8192, 9000)
keep their D48 plans.  Error-model factors per level on the optimized kernels: f32 SW 1.09, D48
0.91, R336 0.74, R363 0.79, R633 0.76; f64 SW 1.99, D48 1.20, R336 1.25, R363 1.27, R633 1.42.
Still to do: a dyadic search for a better exact 3x6x3 point (DPS's is 14% above the class's amp
floor); the Rust port and the rectangular API are the next paragraph.

RECTANGULAR API, SHAPE ESTIMATES AND THE RUST PORT (2026-10-28, after ab4d127;
results/rect_api_2026-10-28.txt).  Greg asked for the latest Perminov commits, the fork's
modular optimizer fixed, the C library to take rectangles and all of it ported to Rust.  (1) The
optimizer was not broken (the empty output came from upstream's binary; retracted above).  (2)
The catalogue: 50 commits since the July 4 clone (3b88e22 .. 3ee3284 of Oct 28): addition-reduced
ternary (ZT) schemes for most shapes, near-optimal ZT schemes from mizopl and MerlijnW70, LITA and
serendipitous-product improvements, .sms read/save (Oct 13), the large tables moved to docs/
(results.md, ranks.md, additions.md); no new rank for 3x3x6, 4x4x4 or 3x4x6, and every new shape
that saves at least a quarter of the products (3x6x8:108, 4x7x9:187) needs 126-215 streams per
pass, so the menu's verdict stands.  One item to screen later: the ternary 3x3x6_m42 with 139
additions (rank 42, two more products than DPS's 40, so +5% GEMM time, but passes a third of our
optimized programs' 374/383/353 operations; accuracy unknown).  (3) The C library's rectangular
API: fmm_sgemm_mkn / fmm_dgemm_mkn (an m x k matrix times a k x n matrix, each with its own
leading dimension), fmm_calibrate_mkn, fmm_plan_mkn; a problem runs at a padded shape when that
pays (every dimension rounded up to the same multiple of 2^a 3^b, the copies priced at 80 GB/s).
test_fmm's new cases -- 3456x3456x1728 calibrated for its shape; 1000x3000x2000, 2048x4096x1024
and 6912x6912x3456 uncalibrated -- are all correct, and the first run found three bugs: (a)
after a calibration every call re-planned (api_nplans was reset without api_next, so the plan
cache never hit): 0.07-0.09 s per call, f64 1000 at 0.089 s against Accelerate's 0.002; (b) an
uncalibrated rectangular shape had no price at all, so the padding search took the only
priceable candidate, 1000x3000x2000 padded to 3072^3 (D48/G6 at 0.12 s against Accelerate's
0.0036); (c) the calibration table (CALIB_MAX 1024) overflowed silently once a rectangular
shape's 118 entries joined the square calibration's 948, dropping entries that every run
re-measured.  Fixes: the cache reset; CALIB_MAX 4096 with a warning; and the planner now prices
an uncalibrated rectangular shape from the square calibration -- GEMM-like entries (leaves, the
GEMM per product, pipelines) at the square size of equal flops, cbrt(m k n) (Accelerate runs
rectangular shapes within 5% of the square rate), a level's passes at the square size of equal
traffic, sqrt(((g1 g2 + r) m k + (g2 g3 + r) k n + (g1 g3 + r) m n) / (g1 g2 + g2 g3 + g1 g3 + 3 r))
-- until fmm_calibrate_mkn replaces the estimates by measurements.  Measured (test_fmm): the
estimates predict within 2%: 6912x6912x3456 f32 SW+4/D48/G6 predicted 0.0790 s, measured 0.0796
(1.26x over Accelerate), f64 D48+4/R363/G6 0.2578 / 0.2565 (1.52x); 2048x4096x1024 f64 D48/G6
0.0177 / 0.0180 (1.10x), f32 G; 1000x3000x2000 f32 G, f64 SW/G4 0.0133 / 0.0144 (1.04x); the
calibrated 3456x3456x1728, once the table holds all its 118 entries: f32 R363/G6 0.0117 / 0.0115
(1.05x), f64 R363/G6 0.0366 / 0.0367 (1.30x) (with the truncated calibration of the first runs
the planner had G and R363/G4).  Planning a new shape costs 0.07 s in C (44 padded candidates x
the DP, linear scans of the table), cached for 64 shapes.  The completed cache (1066 entries per
precision) is copied to results/calib5_{f32,f64}.txt and installed in ~/Library/Caches/fmm, the
library's default, so build/test_fmm runs without FMM_CALIB_DIR.  (4) The Rust port has everything: plan.rs (Shape, Level with
grids, R336/R363/R633), calib.rs (format 5, shape-keyed entries, the six-plan error model, the
same estimates), exec.rs (Split/Merge over rectangular blocks, const generics for the 9-, 16-
and 18-block passes, pipelines over shapes, padding of all three dimensions), planner.rs,
measure.rs, lib.rs (sgemm/dgemm plus sgemm_mkn/dgemm_mkn, plan/plan_mkn, calibrate/calibrate_mkn),
bins and tests (21 square and 7 rectangular plans, padding, the entry points).  crosscheck
against the C library on the shared cache: 26 cases (test_fmm's sizes, a leading dimension
larger than n, an error budget, the four rectangular shapes, both precisions) all identical --
the same plans, the same predicted times to the digit, results bit for bit -- on the capped cache
and again on the completed one.  fmmbench on a copy
of the cache without the rectangular entries made Rust calibrate 3456x3456x1728 itself (12 s
f32, 17 s f64): its GEMM entries agree with the C library's within a few per cent, its passes at
small blocks are slower (SW at products 576x288x288: 0.41 vs 0.18 ms; R363 there 1.24 vs 0.83
ms; D48 at 864x864x432 3.5 vs 3.0 ms -- rayon dispatch and per-chunk allocation, as noted on
2026-10-25 for m 256-512), and its plans at large sizes run as the C library's (f64 8192 0.801
vs 0.815 s; f32 6912x6912x3456 0.0789 vs 0.0796).  Rust plans a new shape in 0.010 s (BTreeMap
range scans).  Still to do: the Rust passes' small-block overhead; the C planner's 0.07 s (index
the table by kind, or memoize the DP); the dyadic 3x6x3 search (the ternary 3x3x6_m42 screen is the
next paragraph: it loses).

TERNARY <3x3x6:42> TRIAL (2026-10-28, after 5fa2198; results/t42_campaign_2026-10-28.txt; the report
doc/matmul_mixed_levels.tex / .pdf).  Greg asked for the catalogue's ternary 3x3x6_m42 to be fetched and
tried, and for a .tex/.pdf report on the mixed approach.  Fetched: the clone perminov_cache/repo
is at 3ee3284 (Oct 28; 185 MB repo, untrusted data, read with python -I).  The catalogue has four
rank-42 ternary 3x3x6 schemes reduced to 139/140/145/150 additions (addition_reduced_ZT/
3x3x6_m42_cr139_cn287 etc.) and a rank-43 one; all expanded from the reduced JSON (an SLP: fresh
variables then forms) and checked exactly against the Brent equations.  Screen (levels.py's metrics):
the 139-addition scheme is the most accurate of the four by far but still amp ratio 5.07 / amp_eq
6.41 in the 3x3x6 orientation (6.17 in 3x6x3, 8.06 in 6x3x3) against DPS's accurate scheme's 2.36 /
2.28 and the 4x4's 2.83; saving 0.778 (two products more), streams 51/60/60, traffic 12.33.  Orbit
floors (orbit_rect.py, 8 starts): amp ratio 2.825 (3x3x6) / 2.831 (3x6x3) = the 4x4 class's 2 sqrt 2,
26% above the accurate 3x3x6 class's 2.242; the published point is 1.8x above its own floor.
Programs: Perminov's reduced forms for the three maps the 3x3x6 orientation uses (L 33, R 39, P 67
additions), re-indexed where another orientation reuses a map and transposed by PLinOpt's transpozer
where it needs the transposed map (3x6x3: 39, 43+6 negations, 66; 6x3x3: 43+6, 33, 63), nine
SLPchecker passes; the fork's optimizer -s 1 -Q -O 500 on the same matrices gives 1-4 more additions on
every one (0.2 s each), so Perminov's forms are the kernels (schemes/t336_*, t363_*, t633_*, same in
schemes/opt).  Library: levels T336/T363/T633 (LVDEF {3,3,6,42} etc.), kernels in both precisions and
the f64 passes of the f32 path, named plans only (not in FUSED, so neither the calibration nor the
Rust port changes); correct at 3456 in every plan tried incl. pipelined ones.  MEASURED on the same
fixed plans as the R levels (run_t42.sh; 13824 and 6912, both precisions, 5/3 interleaved rounds,
FMM_EXACT for f32): the T passes take exactly the R passes' time (13824 f32 L/R/P 0.036/0.020/0.017 s
vs 0.034/0.019/0.017; 6912 0.009/0.005/0.005 for both: bandwidth-bound, two more streams), the two
extra products cost 4-5% on a single level (13824 f32 T336/G 1.286 vs R336/G 1.228 s, f64 5.089 vs
4.858; 6912 f32 0.173 vs 0.165, f64 0.626 vs 0.598), 8-10% on two-level plans (13824 f32 T363+4/T363/G6
0.994 vs 0.906; f64 SW/T363+3/T633/G6 3.573 vs 3.236; 6912 f64 T363+3/T633/G6 0.497 vs 0.451) and
13-16% on the cycle, and the error is 2.2-3.5x the R level's as a single level (13824 f32 err64 1.28e-5
vs 3.80e-6, above the GEMM's own 6.40e-6 where every R plan is below it), 3.7-4x in two-level plans
(9.04e-6 vs 2.46e-6) and 6.5-7x in the cycle.  Verdict: the cleanest confirmation of the cost model's
premise -- two schemes of the same shape differing in rank by two and in pass arithmetic by 2.7x
differ in time by the rank's share and not at all by the arithmetic -- so for a fused-pass library a
scheme search's objectives are rank and amplification, and additive complexity is not one; the T
levels stay out of the menu (no planner campaign needed: a level slower and less accurate than one
already there on every plan cannot be chosen).  The report doc/matmul_mixed_levels.tex (tectonic ->
.pdf, 14 pages) writes up the mixed approach end to end: fused levels and their cost in blocks moved,
the menu screen, the accuracy model and orbit floors, the planner with streams, pipelines, padding,
shape estimates and the error budget, the M4 Pro results (square, rectangular, the planner's
choices), the ternary trial, the two implementations and what is next.  Still to do: the Rust
passes' small-block overhead; the C planner's 0.07 s; the dyadic 3x6x3 search.

EXACT f64 ERRORS AND THE MATCHED-TIME STATEMENT (2026-10-28, late evening, after 5e460a5;
results/f64exact_2026-10-28.txt, run_f64exact.sh).  Greg asked for a crisp statement of whether the
report's best programs beat the best accurate_262-based programs of similar speed on accuracy.  Every
f64 error column today was relerr (the difference from Accelerate's dgemm), and in f64 dgemm's own
error is as large as a plan's -- exact, against the compensated (dd_gemm) product: dgemm 6.69e-15 at
6912 and 1.23e-14 at 13824, D48/G 4.89e-15 / 7.80e-15 -- so relerr neither ranks nor measures plans
(R336/G and R363/G at 6912 both relerr 6.78e-15; exact 4.53e-15 and 2.86e-15); the Oct 25 note that
same-precision relerr overstates accurate schemes applies, and the f64 err64 columns were simply never
run today.  Measured now with FMM_EXACT (reference 13 s at 6912, 110 s at 13824; three rounds).  Exact
errors at matched time, the 3x3x6-family plan against the best 4x4-only plan D48+4/D48/G6: 6912 f32
R363+4/D48/G6 2.26e-6 vs 2.94e-6 (-23%, 5% faster); 13824 f32 R363+4/R363/G6 2.46e-6 vs 4.35e-6
(-43%, 4% faster); 6912 f64 R363+3/R633/G6 3.75e-15 vs 5.60e-15 (-33%, 6% faster); 13824 f64
R363+3/D48/G6 5.81e-15 vs 8.28e-15 (-30%, 6% faster), and R336/R363/G at the same time 6.72e-15
(-19%).  All four are also below one 4x4 level at 1.25x (D48/G: 2.81e-6, 4.16e-6, 4.89e-15, 7.80e-15)
and below the GEMM's own error.  THE EXCEPTION: the planner's 13824 f64 choice SW/R363+3/R633/G6
(3.251 s, 1.91x) has 1.25e-14, equal to dgemm's own 1.23e-14 and 51% MORE than D48+4/D48/G6 (3.703 s,
8.28e-15); it beats the same design in the 4x4 family, SW/D48+2/D48/G6 (3.407 s, 1.72e-14), by 5% in
time and 27% in error, but the planner optimizes time alone and takes the SW level because it pays.
So the 11:12 paragraph's claim that the new plans beat the old family "in both time and error" at
every size was true only at matched time without the SW level: CORRECTED in the report (Table 3's f64
err64 column filled and R363/G rows added, the Results bullets rewritten as the statement, abstract,
intro, Section 4.2, the ternary caption, Discussion, Data).  Single levels, exact: R363/G is the most
accurate level by far, 34-41% below D48/G in both precisions (f32 1.76 vs 2.81e-6 at 6912, 2.73 vs
4.16e-6 at 13824; f64 2.86 vs 4.89e-15, 4.97 vs 7.80e-15) at equal time in f32 and at 13824 f64 (6%
slower at 6912 f64); R336/G 7-19% below; every SW plan is at or above dgemm's own error.  CONSEQUENCE
for the error model: its six factors are fit to differences from the classical GEMM at N_E 2304 in
both precisions, so they carry the GEMM's own error and misrank the accurate levels among themselves
(f64 R363 1.27 > D48 1.20; f32 R336 0.74 < R363 0.79; exact: R363 best), and auto:g inherits it; the
Strassen-vs-accurate separation survives.  To do: fit the model to the exact product (dd_gemm at 2304
is 0.1 s; in f32 the f64 product) and re-validate the "within 25%" claim against err64; consider time
at the GEMM's own accuracy as the default objective (every SW-free plan meets it).  The ternary table's
f64 ratios (2.2-6.5x) are relerr ratios, not exact; the f32 ratios carry that comparison.

GPU COMPARISON (2026-10-28, night; fastmm/gpu_gemm.m, run_gpu.sh, `make build/gpu_gemm`;
results/gpu_gemm_2026-10-28.txt).  Greg asked how the best mixed plans compare with running the
multiplications on the GPU.  The M4 Pro's 20-core GPU through MPSGraph's matrixMultiplication (the
faster of Apple's two paths; MPSMatrixMultiplication is within 3% at 13824 and 10% slower at 3456),
f32, the same inputs as bench_fmm wrapped as shared Metal buffers without a copy (unified memory),
wall clock from encoding to completion, five rounds interleaved with Accelerate's sgemm on the same
inputs.  No MLX or torch on this machine (not installed), and Metal, MPS and MPSGraph have no 64-bit
floating type (MPSDataType: Float32, Float16, BFloat16), so f64 has no GPU counterpart.  TIME, f32:
3456 GPU 0.013 s (6.3 TFLOP/s) vs Accelerate 0.025 and our R363/G6 0.021 -- the GPU 1.6x ahead of
the plan; 6912 GPU 0.099-0.101 (6.6 TFLOP/s) vs Accelerate 0.195 and R363+4/D48/G6 0.141 -- GPU 1.4x
ahead; 13824 GPU 0.946-0.949 (MPSMatrixMultiplication 0.911-0.926; 5.6-5.7 TFLOP/s, the GPU's
throughput falls 15% from 6912) vs Accelerate 1.565 and R363+4/R363/G6 0.907 -- a tie, the CPU plan
0-4% ahead.  The GPU's f16-input path (f32 result) is only 14% faster than its f32 at 13824
(0.79-0.82 s) and its error is 2.5-2.8e-4, the f16 rounding of the inputs.  ACCURACY, f32: the GPU's
product is bit for bit Accelerate's sgemm at every size (vs-sgemm 0; 64/64 sampled outputs equal the
k-ordered FMA chain for the GPU and for Accelerate: both accumulate each output in k order with
FMAs, no split-k), so the GPU's err64 is the GEMM's own -- 3.04e-6, 3.85e-6, 6.40e-6 -- against the
mixed plans' 1.28e-6 (R363/G6 at 3456), 2.26e-6, 2.46e-6: 1.7-2.6x less error than the GPU at every
size.  VERDICT: at 13824 f32 the CPU plan matches the GPU's speed with 2.6x less error; at 3456-6912
the GPU is 1.4-1.6x faster and 1.7-2.4x less accurate; in f64 the GPU does not compete and the
plans' 1.71-1.91x over dgemm stands alone.  Side observations: Accelerate's sgemm interleaved with
the GPU bursts ran 1.81-1.88 s at 13824 instead of 1.565 (one run's min 1.556): the CPU and the GPU
share the package's power and thermal budget, which any hybrid must reckon with; the GPU's wall time
here is its best case (zero-copy shared buffers; a discrete GPU would add transfers).  ESTIMATE, not
measured: a 3x3x6 level over GPU leaves at 13824 f32 would take about 40/54 x 0.95 + 0.07 s of CPU
passes = 0.77 s, 1.2x over the GPU alone, if the leaf products (4608 x 2304 shapes) keep the GPU's
throughput; the passes could overlap the products.  Also measured, the 3456 exact errors the
campaigns lacked: f32 classical 3.04e-6, D48/G6 2.01e-6, R336/G6 1.68e-6, R363/G6 1.28e-6 (all
0.021 s, Accelerate 0.025); f64 classical 4.75e-15, D48/G6 3.70e-15 (0.075 s), R363/G6 2.76e-15
(0.073), SW+3/R363/G6 4.62e-15 (0.069): the planner's pick at 3456 f64 again spends the SW level on
6% of time for 67% more error than R363/G6 (still below dgemm's own).

REPORT: INTRO TABLES, GPU SECTION, GLOSSARY (2026-10-29, evening).  Greg asked for the two chat tables in
the report's introduction (the matched-time accuracy comparison against the best accurate_262-only plan,
and the GPU comparison where it applies, i.e. f32), the plan notation (R363+4/D48/G6 etc.) and the
error measure defined there, and a glossary of the Apple hardware and software terms.  Done in
doc/matmul_mixed_levels.tex (tectonic, 18 pages, no overfull boxes): a paragraph "The result in two
tables" in the introduction (notation; the max-norm error against the exact product; Tables 1-2),
contributions item (v) and the abstract mention the GPU, the Setting paragraph defers to the definition;
new Section 6.1 "The GPU as the alternative" (MPSGraph vs MPSMatrixMultiplication, zero-copy shared
buffers, no f64 on Metal/MPS/MPSGraph, Table 7 with TFLOP/s, the bit-identity with Accelerate via the
sequential FMA chain, the f16 note, the shared power budget, the 0.77 s hybrid estimate flagged as not
measured); new Section 10 "Glossary: the machine and its software" (Apple silicon/M4 Pro, P/E cores and
clusters, SME and AMX, NEON, Accelerate, BLAS/GEMM/sgemm/dgemm, FMA, f32/f64/f16/bf16, GPU and unified
memory, Metal, MPS, MPSGraph, Grand Central Dispatch, Apple clang/macOS 26, TFLOP/s); Data section lists
gpu_gemm.m, run_gpu.sh, results/gpu_gemm_2026-10-28.txt.

REPORT: THE ERROR BUDGET DEFINED, THE GLOSSARY EXTENDED (2026-10-29, night).  Greg asked what GEMM is,
for every abbreviation to be in the glossary, and for the budget semantics to be defined in the paper
(g = 0 can give more error than g > 0; is it growth <= g; smaller g = tighter; does g > 1 make sense).
Added to doc/matmul_mixed_levels.tex (tectonic, 20 pages, no overfull boxes): Section 5 paragraph "The
error budget" -- growth = the plan's predicted error over the GEMM's (prod f_X); g > 0 bounds it (1 = no
worse than the GEMM, < 1 more accurate, > 1 admits plans up to g times the GEMM's error, where the SW
and deep plans live); g = 0 is "no budget", the fastest plan, the setting of every timing in the report,
so g = 0 can return a less accurate plan than a positive g (13824 f64: SW/R363+3/R633/G6 at 1.02x the
GEMM's exact error vs R363+3/D48/G6 at 0.47x under g = 1 with a refit model); cautions: the model's
25% and the contaminated f64 factors (budget 1 in f64 returns the GEMM until the refit; 1.5-2 admit the
accurate levels); the sensible default after the refit is g = 1.  Section 4.2's sentence points to it.
Glossary retitled "the machine, its software, and the report's terms" with a second list: GEMM (cross
reference), scheme/rank, level/pass/plan/leaf, the level names incl. T and X, G/Gk/B2/+p, streams and
pipelines, err64/relerr, error growth / max_growth / auto:g, amp / gamma / N_E / e_0, Kronecker
composite, DPS and DPSST, PLinOpt/SLP/SLPchecker, orbit and GL_n and L-BFGS, RMS/IEEE 754/SIMD, POSIX
threads/FFI/JSON/C11, BLIS/CUDA/Vulkan/Core ML/PyTorch/MLX, GB/s and TFLOP/s.  API note for later: g = 0
meaning "no budget" confused Greg; after the refit make 1 the default and give "no budget" an explicit
value (negative or infinity) in both libraries.

ERROR MODEL REFIT TO THE EXACT PRODUCT, DEPTH FACTOR, DEFAULT BUDGET 1 (2026-10-29, night;
results/budget_campaign_2026-10-29.txt, run_budget.sh).  Greg asked for the afternoon's work: the refit,
Rust parity, a recalibration, the report's exception rewritten.  C (fmm.c, fmm_impl.h, fmm.h): the
calibration's error entries are measured against the exact product (f32: the f64 product of the f32
inputs by cblas_dgemm; f64: dd_gemm, the compensated double-double product, moved from bench_fmm.c into
fmm.c), a seventh entry EG = the classical GEMM's own error at N_E (a cache without EG has the old,
GEMM-relative entries and re-measures all seven, a second; no format bump, the timing entries stay);
the model: base = EG, f_X = E_X / EG (f32 SW 1.41 D48 0.62 R336 0.55 R363 0.45 R633 0.60; f64 1.51 0.72
0.65 0.47 0.64).  FLAW FOUND: with exact factors the per-level product predicts multi-level plans far
too optimistically (D48/D48 at N_E is 2.19x (f32) / 1.53x (f64) the product of two D48 factors: the
first accurate level's benefit, leaves of k/g2, is not repeated), so a budget of 1 still accepted
SW/R363+3/R633/G6 (predicted 0.45, exact 1.02).  Fix: the depth factor rho = E_D48D48 EG / E_D48^2,
applied once per fused level after the first (growth = prod f_X rho^(L-1)); against the exact errors of
the campaigns' plans at 3456-13824 the predictions are within 0.66-1.12 of the measurements for SW-free
plans (the under-predictions at 13824 f64, where the GEMM's own error is 1.3x its sqrt(k) extrapolation)
and over-predict SW plans by up to 1.6x in f32 (safe side); growth within 25%; every SW-topped plan
lands at predicted growth 1.07-1.67 (> 1), every SW-free plan at <= 0.84.  BUDGET SEMANTICS:
max_growth 0 = the default FMM_DEFAULT_GROWTH 1 (no less accurate than the GEMM), > 0 that budget,
< 0 none (bench: auto = default, auto:g, auto:none); nothing within a budget below 1 -> the GEMM.
Rust: calib.rs (ERR_PLANS/ERR_NAMES with "G"/EG, ErrModel.rho), measure.rs (dd_gemm ported with
rayon, exact reference for both precisions), planner.rs (DEFAULT_GROWTH, resolve_growth, growth with
rho, GEMM fallback), lib.rs/README docs; cargo test ok; crosscheck --features cbench: 26/26 identical
plans, predictions to the digit, results bit for bit.  CAMPAIGN (default vs none, exact errors): 13824
f64 default = R363+3/R336/G3 (never measured before): 3.296 s (2.16x over that run's Accelerate 6.30,
1.9x over the usual 6.22), err 6.40e-15 = 0.52x the GEMM's, vs the SW plan 3.267 s 1.25e-14 (1.02x) and
R363+3/D48/G6 3.560 s 5.81e-15; 3456 f64 default = R363/G4 0.072 s 2.76e-15 (0.58x) vs SW+3/R363/G6
0.071 s 4.62e-15 (0.97x); f32 and 6912 f64 unchanged (R363/G6, R363+4/D48/G6, R363+3/R633/G6,
R363+4/R363/G6).  The "exception" of the report is gone: the default is as fast as the SW plan with half
the GEMM's error.  test_fmm all ok under the default: SW-topped picks replaced everywhere (5000 f32
D48/G4; 9000 f32 D48+4/D48/G6; 4096/5000 f64 D48/G3, 13% slower than the SW plans there -- the price of
the guarantee, -1 buys them back; 6912x6912x3456 f32 D48/G3 1.30x, faster than the old SW+4/D48/G6
1.26x).  CACHE GOTCHA: bench_fmm sets FMM_CALIB_DIR=results (its cache is results/calib5_*.txt), the
library reads ~/Library/Caches/fmm; the first campaign script copied the wrong way and test_fmm fell
back to the GEMM everywhere (no EG -> no model -> budget 1 unsatisfiable); fixed, the bench's cache is
installed for the library (results -> ~/Library).  Report: abstract, intro (v) and Table 1 (13824 f64
row = the default's pick, both times from the budget run), Section 4.2 rewritten (exact fit, factors,
depth factor, validation, the old fit's history), Section 5 budget paragraph (0 = default 1, negative =
none, the families' margin), Table 3 (+R363+3/R336/G3 row, SW plan marked "no budget"), new Table 8
(default vs none with predicted and measured growth), the exception bullet rewritten, the choices
paragraph, Table 4's f32 row (D48/G3), Section 8 parity, Discussion, glossary, Data; 21 pages.

REPORT: COMMERCIAL VALUE SECTION (2026-10-29, late night).  Greg asked for the chat's two assessments
-- the commercial value of the software result, and whether the design could speed up a GPU or TPU in
hardware -- as a section of the paper: new Section 10 "Commercial value, in software and in hardware"
(who would use it: f32/f64 HPC with large inner dimensions; excluded: ML's bf16/fp8 and LAPACK/HPL's
rank-k updates; what the result is worth: speed at no accuracy cost, answering Higham's objection;
paths: vendor/open BLAS adoption (BLIS first), consulting, nothing proprietary; limits: f64 moving to
GPUs with Ozaki-scheme emulation, the GPU tie at 13824 f32; in hardware: a kernel/compiler feature at
the SRAM level, not the tensor core (block size), precedents Huang-Yu-van de Geijn GPU Strassen and
Winograd convolution, yes for f64/f32 units (multiplier area), no for bf16/fp8 (operand combinations
not representable), 20-45% per watt for an HPC part, the 1.6x estimate over the M4 GPU); contributions
item (viii); references Higham 2002, Huang-Yu-van de Geijn 2020, Lavin-Gray 2016, Ozaki et al. 2012;
23 pages.  Also earlier tonight: GEMM written out at first use; the direct-sum sentence clarified.

4x4 ACCURACY PAPER: CAYLEY AND THE PROBABILISTIC MODEL (2026-10-30).  Greg asked whether the Cayley
parameterization was ours (no: Cayley 1846; the use in the orthogonal sub-orbit search, search_orth.py,
is ours), whether any referenced paper used it that way (no: DPS minimize gamma_2, which is
orthogonally invariant, and drop the orthogonal part by an Iwasawa reduction, using rotations and
Householder reflections only to sparsify; checked all four DPS papers on arXiv, DPSST26, Hell's Bells
and Perminov locally), and whether max-norm growth and amplification are a standard way to look at the
error (the worst-case coefficient-norm bounds are standard -- Brent, Bini-Lotti, Higham, DDHK, Ballard
et al., DPS -- the root-sum-square amplification is a probabilistic model in the line of Higham-Mary
2019 and Ipsen-Zhou 2020, and the full-group search including the orthogonal sub-orbit is ours).  Two
paragraphs added to doc/matmul_4x4_rank48_accurate262.tex: before the sub-orbit paragraph of the search
section (the contrast with DPS, the Cayley transform defined, why the sub-orbit is where the minimum can
move) and after eq. (amp) in Section 8.2 (the amplification placed among the probabilistic analyses,
with Brent70/BL80/Higham02/DDHK07/BBDLS16 as the worst-case side); references Cayley1846, HM19, IZ20
added (page numbers to be verified); tectonic, 21 pages.  A possible further paper: a predictive error
model for fast matrix multiplication (amp derived, the depth factor explained, the full-group orbit
minimization, validation across schemes and precisions) -- noted, not started.

The Rust port (2026-10-25; `rust/README.md`; `results/rust_vs_c_2026-10-25.txt`,
`rust_crosscheck_2026-10-25.txt`, `rust_pass_pool_2026-10-25.txt`, `rust_calib_2026-10-25.txt`).
The whole library in Rust, module for module:
- `plan.rs`: plans.
- `calib.rs`: the calibration and its cache, in the C library's file format, so either library
  reads the other's cache.
- `planner.rs`: the planner, with pipelines, the error budget and padding.
- `exec.rs`: the executor. Passes run as row chunks on a rayon pool; GEMM streams and pipelined
  passes run as tasks on the same pool.
- `measure.rs`: the calibration's measurements.
- `lib.rs`: the entry points `sgemm`, `dgemm`, `plan`, `calibrate` and `release`.

Binaries: `fmmcal` fills the cache, `fmmbench` runs test_fmm's cases, and, behind the feature
`cbench`, `passbench` and `crosscheck` run against the linked C library.  Unsafe code is limited
to the FFI declarations in `sys.rs` (Accelerate's two GEMMs and its threading switch, and the
threads' scheduling class), behind safe wrappers that check the slices; everything else is
`#![deny(unsafe_code)]`.  On the same cache:

- Results: bit for bit identical to the C library's, with the same plans, in all 18 cases of
  test_fmm (both precisions, 1000-9000, padded sizes, a leading dimension above n, a budget);
  the calibration's three error measurements agree to all nine digits.
- Speed: alternating rounds of test_fmm and its port, Rust/C 0.95-1.03 per case (best of two
  rounds each, geometric mean 0.99); "over Accelerate" is against its best time in all runs:

| case | C | Rust | Rust/C | over Accelerate |
|---|---|---|---|---|
| f32 4096 D48/G6 | 37.6 ms | 36.9 ms | 0.98 | 1.14x |
| f32 8192 D48+4/D48/G6 | 0.240 s | 0.238 s | 0.99 | 1.39x |
| f32 16384 D48+3/D48/G6 | 1.726 s | 1.694 s | 0.98 | 1.60x |
| f64 2048 D48/G6 | 17.8 ms | 18.2 ms | 1.02 | 1.16x |
| f64 4096 SW+4/D48/G6 | 0.1205 s | 0.1190 s | 0.99 | 1.41x |
| f64 8192 D48+4/D48/G6 | 0.815 s | 0.814 s | 1.00 | 1.64x |
| f64 9000 D48+4/D48/G6 at 9008 | 1.043 s | 1.016 s | 0.97 | 1.78x |
| f64 16384 SW/D48+4/D48/G6 | 5.818 s | 5.835 s | 1.00 | 1.99x |

- Passes: on the rayon pool the Rust pass driver is within 0.2-2.7% of GCD; the feasibility
  test's thread per pass was 1-8% behind.
- Calibration (three C and three Rust calibrations, alternating; the third Rust one after the
  fix below): each library repeats itself to 2-4% per group of entries.  Rust is slower on small
  passes (SW blocks of 256: 1.9-3x; 512: 1.4x; D48 256: 1.3-1.5x), the pool's dispatch where a
  pass takes 0.1 ms, and 2-12% faster on SW passes from 4096 and D48 passes from 2048; GEMMs
  inside a level and pipelines agree within 4%.  With the leaves
  timed where the library runs them (see the traps below), the lone GEMMs agree with C's
  (geometric means 0.98-1.00).  The exception is f32 4096 at 1.15, a size whose GEMM runs at
  either 42 or 48-50 ms.  The Rust-made cache's plans then differ from the C-made one's only in
  the pipelines' pass threads (2-3 against 3-4), a choice in which the C calibrations also vary
  among themselves.  The Rust library on its own cache, against on the C-made cache, alternating:
  0.98-1.02 per case (16384 f32 D48+2 1.6% faster than D48+3; 4096 and 8192 f64 three pass
  threads 1% faster than four).

Traps on the way:
- A zeroed Vec gets its pages from the system only on first write.  The first Rust calibration
  therefore timed page faults into the largest sizes, where a single run is timed (SW passes at
  8192 +35%, one GEMM at 16384 +10%).  Timed buffers are now written first, as C's memset does.
- A lone multi-threaded GEMM issued right after work on the rayon pool runs 15-25% slower once
  GEMM streams have run on the pool (f32 2048 6.2-6.9 ms against 5.1 ms), and stays slower.
  The same GEMM after work on fresh scoped threads runs at full speed.  The first Rust
  calibration timed the lone GEMMs on the pool after an eviction on the pool, so it overstated
  them by 15-20% and picked D48/G6 over the classical GEMM at 2048 f32.  The leaves are now
  timed where the library runs a classical plan, on the calling thread, after an eviction by
  scoped threads.  For the same reason fmmbench runs its Accelerate reference on the main
  thread, as test_fmm does; on a pool thread it read up to 20% slow.  The cause is not
  established: SME state left on pool threads that ran streams was tested and not confirmed.
  The C library does not show it; GCD's threads park at once, where rayon's spin a while before
  sleeping, which may be the difference.
  `examples/gemm_after_level.rs` and `examples/reference_after_fmm.rs` reproduce it.

Engineering lessons (each worth a large factor, each easy to miss):

- The compiler did not vectorize the 64-stream fused loops (it gave up on overlap checks);
  `#pragma clang loop vectorize(assume_safety)` fixed it: 4.3x on the passes.
- Scratch blocks of power-of-two size all start at one offset modulo the cache's set span,
  so element c of all 64 streams maps to one cache set; padding the blocks by 1040 elements
  gave another 2.5x.
- Compare against the best classical variant, with interleaved repetitions: Accelerate's
  rate depends on block size and drifts between runs.

## Cost model: the operations that matter

For one fused level of an <g x g x g : r> scheme on n x n matrices (m = n/g):

    T(n) ~ r * T_below(m)  +  3 (g^2 + r) m^2 w / B

with T_below the time of the plan below (a GEMM, priced inside the level, or another level), w
the word size and B the achieved streaming bandwidth (120-135 GB/s in our passes, against about
270 GB/s peak).  The planner (`auto`) uses measured pass times per level type and block size in
place of the bandwidth term; predictions hold to 0.3-3% at n = 8192-16384.

Which operations matter depends on the implementation:

| implementation | what costs time beyond the products |
|---|---|
| one block operation at a time (typical libraries) | the program's operation count (what our 201 minimized) and its temporaries |
| fused streaming passes (ours) | the number of blocks read and written per level: the scheme's shape (g, r), not the point in its class |
| transforms fused into GEMM packing and epilogue | the nonzeros of L, R, P: each S_k is packed from nnz(L_k) blocks, each product feeds nnz(P column) blocks of C |

## Plan

1. **Hybrids and depth selection** (done 2026-10-24): automatic (`auto`), validated above.
2. **Calibrate and validate the cost model** (done 2026-10-24): predictions within 0.3-3% at
   8192-16384, the choice right at every tested point.
3. **Use the whole machine.**  A level's r products are independent.  GEMM streams (done
   2026-10-24): 6-14% off the best plans.  NEON products on the idle cores (tried 2026-10-24):
   at most 1-3%, fragile, not adopted.  Pipelined passes (done 2026-10-24): 8-22% off the
   deep plans; the planner chooses streams, pipelines and pass threads (2, 3, 4) per plan.
   The top levels' passes (tried 2026-10-24): two-level pipelines for three-level plans, -2.3%
   at 16384 f64, neutral or worse elsewhere, not in the planner; the top passes of two-level
   plans would need output groups that re-read their inputs (est. 1-2%).  Accuracy budget
   (done 2026-10-25): `auto:g`, from a per-level error model validated within 25%.
4. **Cheaper passes.**
   - Keep the temporaries for one product in cache instead of materializing all 48.
   - Accumulate each product straight into its C blocks (no stored M_k), trading the P pass
     for extra C traffic per product.
   - Fuse L and R into GEMM operand packing (S_k never written to memory), the "Strassen
     reloaded" approach.  Accelerate is closed, so this needs our own GEMM micro-kernel (SME2
     intrinsics on this machine) or an open GEMM (BLIS) on another machine.
   - Non-temporal stores, prefetching, and placement across the two 5-core performance
     clusters (each has its own 16 MB L2).
5. **Scheme search with practical objectives.**  Point the existing search machinery at
   the costs that matter instead of operation counts:
   - for packing-fused implementations, minimize the nonzeros of L, R, P over the class
     (Alexandre's sparsest point, 624 nonzeros against our 696, is the natural start);
   - for fused passes, prefer shapes with the best ratio of saved products to blocks moved:
     rectangular schemes (<4x4x8>), product schemes (<8x8x8:336> = ours x Strassen), 3x3:23
     for sizes 3^k * m (screened 2026-10-27, `matmul/gamma3/`: a 3x3 level is slower per saved
     product and not more accurate than a 4x4 level, see the 3x3 ACCURACY SCREEN paragraph; 5x5:93
     screened 2026-10-28, `matmul/gamma5/`: passes at half the bandwidth and no class more
     accurate, see the 5x5 SCREEN paragraph);
   - register pressure (live values) of the fused program, if the passes ever become
     compute-bound.
6. **Other machines and precisions.**  x86-64 with MKL and BLIS (AVX-512, AMX), the Apple
   GPU (Metal Performance Shaders) and NVIDIA tensor cores; bf16/fp16, where error growth
   matters (we measured about 2x error per level: f32 relative error 5e-6 one level, 1.6e-5
   for our 4x4 level, 3.7e-5 three levels at n = 16384).
7. **A library entry point** (done 2026-10-25): `fmm.h`, `libfmm.a`, tested against
   Accelerate; any size inside the calibrated range (interpolation and padding, done
   2026-10-25).  Rust port (done 2026-10-25): crate `fmm` in `rust/`, only FFI declarations
   unsafe; same plans, speed and results (bit for bit) as the C library.  Rectangular levels
   (done 2026-10-28, both libraries): plans track (m, k, n) and DPS's accurate <3x3x6:40> in
   its three orientations is in the menu (RECTANGULAR LEVELS IMPLEMENTED paragraph).
   Rectangular problems through the API (done 2026-10-28, both libraries): `fmm_sgemm_mkn` /
   `fmm_dgemm_mkn`, `fmm_calibrate_mkn`, `fmm_plan_mkn` and the Rust `sgemm_mkn` etc., priced
   from the square calibration until calibrated for the shape (RECTANGULAR API paragraph).
   Next for both: alpha / beta and transposes; the Rust passes' small-block overhead.  The ternary
   <3x3x6:42> levels (T336/T363/T633, 2026-10-28) are in the C library for named plans only: slower
   and less accurate than the R levels on every plan (TERNARY paragraph); report doc/matmul_mixed_levels.pdf.

## Milestones

- M1 (done 2026-10-24): harness, correctness against classical, honest numbers.
- M2 (done 2026-10-24): hybrids measured; calibrated planner (`auto`) validated at
  2048-16384 in both precisions.
- M3 (done 2026-10-24): the whole machine: GEMM streams (6-14%), NEON products (tried, at most
  1-3%, not adopted), pipelined passes (8-22%); auto at 1.17-1.60x (f32) and 1.19-2.01x (f64)
  over the best classical variant at 2048-16384.
- M4: packing fusion prototype (own GEMM kernel or BLIS) and its gain.
- M5 (first result 2026-10-28): the sub-scheme menu screened by the practical objectives
  (`matmul/levels/`), the 3x3x6 family added as rectangular levels, and the planner's best plans
  now 4% faster and 40% more accurate than the 4x4-only ones at 13824 f32, 1.91x over Accelerate
  at 13824 f64.  Later the same day: rectangular problems through both libraries' APIs, priced
  by shape estimates until calibrated (within 2% of measurements), and the Rust port at parity
  with the C library (plans, predicted times and results identical on 26 cases).

accurate_260 (2026-10-31, `campaign_var.sh a260`, results/a260_summary_2026-10-31.txt): lns48 seeded from accurate_262's
published programs took R from <67, 11> to <66, 10>, so the scheme costs 72 + 76 + 112 = 260 with byte-identical matrices
and every growth factor unchanged.  Rounding model: L + R 5.74 to 5.94, worst output 7.22 to 7.59 (the five 76-operation
programs score 7.52 to 8.50, none reaches 7.22).  Measured against exact references on identical inputs, new / published:
n = 4096 and 8192 (36 pairs) 0.995, 1.018, 1.005 at 1-3 levels; n = 1024 (20 pairs) 0.987, 1.001, 1.028, 1.033, 1.028 at 1-5
levels.  So within noise on large sizes and about 3% worse at depth, as the Oct 26 rule predicts from the model.  Speed, five
alternating rounds: mean ratio 0.994-1.008 (not an idle machine; see the correction below).
A better 260 the same day (`slpopt search --maxops`, 28 distinct 76-operation programs, all three sides polished under their
budgets, then signnorm48.py; gamma/slp/a260n_*, identical errors to the set measured, 16 of 16 pairs): modelled 7.12.  Measured
geometric mean ratios to the published programs: n = 4096, 8192 (36 pairs) 1.005, 1.020, 1.007 at 1-3 levels, standard errors
0.008; n = 1024 (20 pairs) 1.019, 0.987, 0.995, 0.961, 0.951 at 1-5 levels.  So 4-5% better at 4-5 levels on n = 1024, which no plan
uses (error there is 3.6 to 9.2 times classical), and level to about 2% worse at the one or two D48 levels the plans do use, the
2-level figure being 2.5 standard errors (the first 260 showed 1.8% there too, against the same baseline).
results/a260p_summary_2026-10-31.txt.
Correction, 2026-10-31 evening: both speed tests above ran with a hung job of mine holding one core (10:25 to 17:47), so "idle"
was false, and they reported one setting, f64 n = 4096 D48/G6, at +3.3%.  Rerun after stopping it (nine rounds, order swapped each
round, top CPU users logged each round; results/speed_a260n_rerun_2026-10-31.txt): all eight settings 0.988-1.007 by mean, overall
0.999 +- 0.002, that setting 1.007 +- 0.014.  So the two operations save no measurable time, and the +3.3% was noise.  Load does
not affect the error measurements.  Decision: the library keeps the published programs, no gain in time and none in error at the
depths it uses.  The 260 stands as an operation count.
Paper, 2026-11-01 (Greg asked): accurate_260 is in doc/matmul_4x4_rank48_accurate262.tex: Section 8.4 "Two operations fewer", rows in
Tables 3, 7 and 8 (paper_acc262.py, build bench_fmm_var_a260n), a sentence each in the abstract, Sections 1 and 3, the Recommendation and
the Outlook, Table 1's caption, Patel cited, date November 1.  The title stays, since accurate_262 is the scheme's name.  The rows are measured on the
published set itself: `NO_SPEED=1 campaign_var.sh a260n`, 264 of 264 errors identical to a260p (the two differ only in negations, and
rounding is sign-symmetric; binaries and programs checked to differ) and 264 of 264 baseline values identical to the Oct 25 campaign;
results/accuracy_{,deep_}{a260,a260p}_2026-10-31.txt, accuracy_{,deep_}a260n_2026-11-01.txt.  Regenerating without the new rows reproduces
the three table files byte for byte.  Re-verified from the files: SLPchecker against the published matrices with a corrupted control,
slp48check 0 of 4096, all 18 scalings halvings, no negations; PLinOpt main (1302cc6) and arXiv:2609.12027v2 still give 262.  Corrections made
on the way: "11% less modelled pass error" for the model-searched set was 7.22/6.47 - 1, it is 10% less (6.47 against 7.22), fixed in the
paper's abstract and Section 8.1, matmul_mixed_levels and the entry above; Table 3's caption gave 16 double-precision instances to "the
first five schemes" and 10 to the rest, wrong for the f64-pass row (none) and for the Q(sqrt2) point and rational (16); three statements of
Sections 5 and 7 said "of all" or "the four programs" and now name the programs of Section 5.2, because the f64-pass and searched rows already
broke them.  Not in the paper: the turning results, the abstract's "orbit's minimum" wording, and any line separating the error exponent
9/4 from the recent bound omega <= 9/4 (unrelated, memory matmul-track).  Its Data section lists these files, which reach the public repository only with a push.

Alternative bases (2026-10-31, Greg's question on Stapleton's 169 + 43 circuit, github.com/Joshua-Stapleton/fmm-helper-exchange,
methods/basis/certificate_4x4_169_43; his files are not committed): no faster accurate plan.  `altsim.py` interprets the programs
block by block in f32 against an f64 product (results/altbasis_sim_2026-10-31.txt).  Means of uniform and normal inputs at n = 4096,
1-3 levels, as multiples of the classical f32 GEMM's error: accurate_262 0.71, 0.76, 1.14 (bench 0.73, 0.79, 1.17); our 201 2.6, 8.4,
34 (bench at 8192 2.5-2.7, 8-9, 32-35); the ordinary 204 3.0, 10.4, 45; Stapleton's kernel 169 + conversions 43, cond(CoB) 12.2, 12.2,
5.8, gives 3.1, 10.5, 47, so the error is the 204 scheme's, not the conversions'.  PLinOpt's alternative basis of accurate_262
(-16ALT, -16CoB, kernel 184 + conversions 142, cond about 8) gives 0.69, 0.77, 1.26, and at n = 1024 0.83, 1.08, 2.1 against
0.77, 1.00, 1.65.  Neither can be faster in this library, which was not modified for this test.  Passes are bound by memory
traffic: 201 against 315 operations, 36% fewer at both levels of D48+4/D48/G6, moved the plan by under 1% on Oct 25.  At one level a
fused pass computes L directly, so splitting it into CoB and ALT only adds work.  At two levels, using the kernels' 16 canonical rows
in place would take inner passes from 48 writes to 32, and per side the traffic comes to 14 n^2 with both conversion levels in
one pass or 16 n^2 with two, against 16 n^2 today (arithmetic, not measured); one pass over 256 sub-blocks is unrealistic, a 5x5
level's 118 streams already run at half the bandwidth.

The 2x2 level's programs: DPS's dyadic accurate point (2026-11-02; Greg asked whether the 2x2 schemes of DPS's ISSAC 2024
paper, hal-04441653, were considered, then "less error and the same time, let's do it").  They were considered: cited as DPS24
in both papers, growth factors in the accuracy paper's Table 1, and the Q(sqrt3) point scored by the menu screen on Oct 28 (amp_eq
3.855 against accurate_262's 2.828, R336's 2.280: a 2x2 level saves 12.5% for 8.25 n^2 of traffic, 40% more per product saved than
R336 or D48, so no 2x2 scheme is a middle level, and the Kronecker square keeps the 3.855 at rank 49).  The one place a 2x2 level
enters is the top of deep f64 plans, where SW (Winograd's 15-addition variant, chosen for the operation count before the fused
passes showed the count is free) was rejected by the default budget by a hair (growth 1.07) and the budgeted pick tied it within
1%.  The swap: the level's programs are now PLinOpt's 2x2x2_7_DPS-evenpow-12.2034 (Eq. 38 of DPS24: coefficients 1, 1/2, 1/4,
exact scalings; Brent exact; amp 1.474 against Winograd 2.121 and Strassen 1.732, gamma_inf2 6.05 against 8 and 6.83, gamma_21
12.2034; amp_eq 4.865, g_eq 10.84; the Q(sqrt3) point's 1.323 was not taken, its constants round), as cancellation-free programs
from PLinOpt's optimizer -D (L 8 + 3, R 8 + 3, P 11 + 3 additions and scalings, 27 + 9 = 36 operations, the paper's Table 4 count;
the kernel-method and transposed programs had 3-5 cancelling additions each and were not used; SLPchecker and an independent
exact check against the .sms; schemes/opt/dps7_{L,R,P}.slp, one operation per line so kron() still forms SW2 from them).
gen_kernels.py --sw winograd|PREFIX (default dps7); SW_PROGRAM and SW_OPS join the calibration cache's kernels key in C and Rust
(the Oct 29 caches, which were measured with Winograd's kernels, are kept as results/calib5_*_winograd_2026-10-29.txt and, with
the key rewritten, as results/calib_winograd_2026-11-02/ for the Winograd binary, make build/bench_fmm_winograd).  Measured, both
binaries alternating, exact errors (results/sw_dps7_2026-11-02.txt): the level alone 0.88-1.35x the GEMM's error at 4096 and 8192
in both precisions against Winograd's 1.44-1.95x (ratios 1.3-1.8 at one level, 2.5-3.6 at two, 3.7-4.0 at three, 5.1-6.3 at four
recursive levels); the calibration's SW factor 1.41 -> 1.05 (f32), 1.51 -> 0.97 (f64), the other factors and rho unchanged within
1%; pass times identical (8192 f64: L 0.010 R 0.010 P 0.009 s both), every plan's time within +-1% of the other binary's.  Plans
with a 2x2 level on top lose 25-31% of their error: SW/R363+3/R633/G6 at 13824 f64 8.66e-15 against 1.25e-14 (GEMM 1.23e-14) in
3.25 s either way, SW+3/R363/G6 at 3456 f64 3.47 against 4.62e-15 (GEMM 4.75), SW/R363/G6 at 6912 f64 4.43 against 6.40e-15
(6.69), SW/D48+2/D48/G6 at 13824 f32 6.30 against 9.13e-6 (6.40) and at 6912 f32 4.40 against 5.95e-6 (3.85: the one plan still
above the GEMM, three levels and twice as slow as the best there).  The default budget now takes SW+3/R363/G6 at 3456 f64 (0.071 s,
0.73x) over R363/G4 (0.072 s, 0.58x); at 13824 f64 R336+3/R363/G3 (3.26 s, 0.55x) and SW/R363+3/R633/G6 (3.25 s, 0.70x) are
within 0.5% and it takes the first; at 6912 f32 it still rejects SW+4/R363/G6 by a hair (predicted growth 1.02, measured 0.58:
the depth factor, fitted on D48/D48, over-charges a level whose own factor is near one) for R363+4/R633/G6 at the same 0.14 s.
The new calibration is installed (results/calib5_*.txt and ~/Library/Caches/fmm); test_fmm, the Rust crosscheck and cargo test
in results/sw_dps7_tests_2026-11-02.txt.  Report: Section 4.4 "The 2x2 level's programs" (page 9, the last subsection of Accuracy), rows in the level and menu tables,
and the sentences that said the Strassen plans breach the budget; the accuracy paper's Data section notes that its Winograd rows
need --sw winograd now.  Not done: a dyadic 2x2 point searched for our amplification measure rather than DPS's gamma_21 (the
Q(sqrt3) minimum is 1.323, a 10% margin over 1.474 at most, at one level of one plan), and a depth factor fitted per level.

Figure 1, the plan drawn (2026-11-03).  Greg asked for a diagram in the report's introduction showing three levels, from
the flat matrices at the bottom composing up in blocks through the GEMM and the accurate schemes.  doc/matmul_mixed_levels.tex
now loads TikZ and draws SW/R363+3/R633/G6 at n = 13824 f64, the plan the introduction's own example names (Figure 1, page 3,
referenced from that paragraph): four bands from the problem at the top to the leaves at the bottom, each showing the operands
and product (A B = C, then S_i T_i = M_i, S_ij T_ij = M_ij, S_ijk T_ijk = M_ijk, the notation of Section 2.1) cut into the
level's grids with the block dimensions (2x2 of 6912^2; 3x6 of 2304x1152, 6x3 of 1152x2304, 3x3 of 2304^2; 6x3 of 384^2, 3x3
of 384x768, 6x3 of 384x768; flat 384x384, 384x768, 384x768), the counts on the right (1, 7, 280, 11,200 GEMMs against 23,328
classical), gray down arrows for the L and R passes (7, 40, 40 factors) and black up arrows for the P passes composing the
products into the blocks above (C's 4, M_i's 9, M_ij's 18).  The caption gives the measured 3.25 s, 1.91x and 0.70 of the
GEMM's error (Sections 4.4 and 6).  Macros \blockgrid, \matbox, \flatbox in the preamble; the figure is [tp], band pitch 3.3
and scale 0.93, because at full size it exceeded \topfraction and fell to a float page at the end.  Date November 3; 25 pages.

Figure 2, the three programs of a level (2026-11-03).  Greg asked for a figure explaining L (Left), R (Right) and P (Product)
with the fast accurate 2x2 scheme as the example: the SLP of Table 4 of DPS's ISSAC 2024 paper (hal-04441653v2,
~/Downloads/strassenaccurate.pdf) divided into four boxes with the data flow labelled: A into the L box (t_0..t_6), B into
the R box (s_0..s_6), both into the products box (p_1..p_7), the products into the P box, C out.  Placed in Section 2.1
(Figure 2, top of page 6), referenced from its text, from Figure 1's caption and from the glossary.  Transcribing the table
exposed a typo in it: as printed (t_3 = a_12 + r_1) the program returns c_21 and c_22 but not c_11 and c_12, and no output
matrix P fits its L and R (scratchpad t4/check_t4.py, solve_t4.py: exact rationals, Brent equations); with t_3 = a_12 - r_1
it computes AB exactly on 200 random rational inputs, all 64 Brent equations hold, entries in {0, 1/4, 1/2, 1}, and its seven
rank-one terms are PLinOpt's 2x2x2_7_DPS-evenpow-12.2034 term for term in the same order (the file the library's dps7
programs compute), so the figure carries the corrected sign and its caption says so.  The table's scratch values r_1, r_2 of
the left program are renamed q_1, q_2 in the figure (r would read as Right), and the factors of p_7, inline in the table,
are t_6 and s_6, so that the products box holds the seven multiplications and nothing else.  Table 4 costs 27 additions and
6 halvings; the library's cancellation-free programs 27 additions and 9 scalings.  Nothing in the library is affected (it
never used Table 4).  Not told to DPS; Greg decides.  26 pages.
Eq. (38) checked against it (2026-11-03, Greg asked whether an entry of (38) shows the sign, or whether (38) is off too):
the three matrices of Eq. (38) (page 8 of hal-04441653v2, transcribed from the rendered PDF, scratchpad t4/eq38_check.py)
equal the corrected table's L, R and P^T row for row; the fourth row of (38)'s left matrix is (0, 1, 0, -1/2) = a_12 - a_22/2,
the minus sign, so (38) is right and only Table 4's t_3 is off (with the printed plus, t_3's row would be (0, 1, 0, 1/2), which
is row 7, t_6's).  The caption now cites that row.
Greg asked why the r's became q's: no reason beyond caution (r beside an L/R/P explanation); at his request the figure keeps
Table 4's r_1, r_2, with a parenthesis in the caption that they are scratch values of the left program (2026-11-03).

Abstract wording (2026-11-03).  Greg: "at 13824 f64 it finds a plan as fast as the Strassen-topped one" does not say what the
Strassen-topped one is.  The abstract now says it: the fastest plan there puts a 2x2 level over two 3x3x6 levels and, with
Strassen-Winograd's programs in that level, had the GEMM's own error, so the budget took two 3x3x6 levels alone, as fast to
within 1% at 1.9x over Accelerate with half the GEMM's error.  The body's other shorthands went the same way: "plans without a
Strassen level" -> "without a 2x2 level" (model validation, results), "the Strassen-topped plans" -> "the plans with
Strassen-Winograd's 2x2 level on top" (planner), "the Strassen plan's 3.27" -> "that plan's" (the plan is named just before),
and the results item now says that with the dyadic point's programs SW/R363+3/R633/G6 passes the default budget.

Level names spelled out (2026-11-03).  Greg asked what the D and R of D48 and R336 stand for; the paper never said.  The
introduction's paragraph that defines the names and the glossary's entry on the levels now say it: D for the scheme's authors,
Dumas, Pernet and Sedoglavic, 48 for its rank; R for rectangular, the digits the grid g1 x g2 x g3 the level cuts the problem
into (two conventions, chosen on Oct 24 and Oct 28).  Figure 1's level-3 product reads M_ij = S_ij T_ij like the other bands,
at Greg's suggestion.  The two added lines pushed Figure 2 from the top of page 6 (text below it) to a float page: its source
now sits before the "Each pass is fused" paragraph and it is [t] rather than [tp], so it lands at the top of the page after its
reference instead of on a page of its own.

"The larger expansion belongs at the smaller level" (2026-11-03): Greg asked whether smaller meant size or lower.  It meant
the lower level, nearer the leaf, whose sub-problems are smaller (SW/D48/G 9.75 n^2 words per side against D48/SW/G 12.25);
the introduction now says so.

Words, W and the larger products (2026-11-03).  Greg asked three things of the report.  (1) "after two levels its products
are larger": larger matrix products, not larger scalars; the introduction's shape item now says the block products handed
down after two 3x3x6 levels are larger matrix products (at 13824, 768x768 by 768x1536 against 864x864 by 864x864 after two
4x4 levels, 1.4x the work each), which Accelerate runs at a 13% higher rate.  (2) What a word is: one matrix element, an
f32 or an f64; Section 2.2 now opens by saying so, w is its size in bytes (4 or 8), the bandwidth symbol is a calligraphic B
instead of B (which was also the right operand; beta, tried first, is BLAS's scalar in the glossary's C <- alpha AB + beta C), W(m,k,n) of Eq. (2) is the words a level's three passes move, and a scheme's traffic
is W(n,n,n)/n^2 = 3 + r(1/g1g2 + 1/g2g3 + 1/g1g3), written with its arguments everywhere instead of the bare W/n^2; the
first "words" in the introduction carries "(matrix elements)" and the glossary has an entry "Word, traffic".  (3) Figure 1
rebuilt with M_ij = S_ij T_ij (the previous entry).

Notation audit after the W cleanup (2026-11-04).  Greg asked whether the depth-factor section (4.2) needed the same word/W
cleanup.  It has no words or W, but an inventory of every math symbol in the report (scratchpad script symbols.py: each
letter with the lines it appears on) found five letters carrying two meanings, as B had.  L was the number of fused levels
in rho^{L-1} (the error model, its text, the planner's growth) and the left pass and matrix everywhere else: now d, a plan
of d fused levels under the depth factor rho^{d-1}.  T(m,k,n) was the time of a level in the cost equation while T_i are
the right factors of Figures 1 and 2: now time(m,k,n) and time_below, in words like err(plan; m,k,n) and cost(s).  beta,
the bandwidth since Nov 3, is BLAS's scalar in the glossary's C <- alpha AB + beta C and the Discussion's "alpha, beta and
transposes": now a calligraphic B, folded into the Nov 3 commit (67a8f32, amended from da38b7a).  k was the inner dimension
and the stream count of the leaf Gk in Section 2.4, the planner and the glossary: now the leaves G3, G4, G6 by name (three,
four or six streams; the glossary says the digit is the stream count).  g was the error budget (max_growth, auto:g) in the
same planner section as the grids g_1 g_2 g_3 and g_X: now b, and the padding exponents 2^a 3^b of the introduction and the
planner are 2^i 3^j so that b has one meaning.  In the same section the opening sentence attached "growing like sqrt(k)
with the inner dimension" to the depth factor; the GEMM's error scale is what grows, and the sentence now says so.
Glossary: the "Error growth" entry omitted the depth factor (the growth is rho^{d-1} prod f_X, as the planner says); the
symbols entry gains f_X, rho and d; the word entry gains the bandwidth.  Left alone, with reason: Table 4's r_1, r_2, t_i,
s_i, p_i in Figure 2 (its names, confined to the figure and its caption); p the pass-thread count beside the P pass; X a
level in both the math and the ternary table's typewriter X; s and t the shapes in the planner's recurrence.  No number
changed.  26 pages, no undefined references, Figures 1 and 2 on pages 3 and 7; the build's warnings are the bibliography's
underfull lines, the same as before.

README for fastmm (2026-11-04).  Greg asked for a README, after pushing the repository.  The README says what the
library is (fused levels of D48, R336/R363/R633, SW over Accelerate GEMM leaves, planner, budget), the measured 1.38-1.89x
at 6912-13824 under the default budget, the fused-pass idea and the 12 n^2 against 38 n^2 words, the plan-name syntax,
the requirements (Apple silicon, clang, Accelerate, Python with numpy, a PLinOpt clone at dps48/plinopt for the
4x4 programs), the build and bench_fmm usage with its methods and the FMM_* variables, the library's entry points, the
files, and which logs the published numbers come from (orig315_2026-10-25, accuracy_campaign_2026-10-25,
altbasis_sim_2026-10-31, the report's results table).  The Rust crate keeps its own README.  Not pushed.

**2026-11-11 evening: the mixed-levels report goes final.**  Greg: drop the "since November 2" history and write the
report with the final best results.  The dyadic SW programs and the November 2 recalibration changed the planner's
picks at all five points the report shows (13824 f64 R336+3/R363/G3, 13824 f32 R363+4/R336/G6, 6912 f64
R336+2/R363/G6, 6912 f32 R363+4/R633/G6, 3456 f64 SW+3/R363/G6 by the default budget), and some SW rows were never
measured with the dyadic programs, so the campaigns are re-run: run_final.sh (cd016fe; fresh calibration at 13824
both precisions with exact error factors, installed for the library; square 3456/6912/13824 x f32/f64 with the
GEMM, auto, auto:none and the compared fixed plans, exact errors; the ternary trial; test_fmm, Rust tests,
crosscheck, Rust vs C).  Greg chose to run it after the depth-3 kres check ends (~4 am 11-12), started by a waiter;
output results/final_campaign_2026-11-12.txt.  Then every table and number in doc/matmul_mixed_levels.tex is
rewritten from it, the Winograd programs kept only as Section 4.4's comparison (the 11-02 A/B).  Done before the
run: the SW citation fixed ([1, Eq. (38)], arXiv:2402.05630v2 in the bib), "40 products of 54" in Figure 1, the
notation as Table 1 with a source column (Strassen69, DPS24, DPS25/26a, PLinOpt, S26b, Smirnov13, DPS26b,
Perminov, Accelerate, logic), the introduction pointing to it.  bench_fmm silently keeps only the first 16
methods of -m.

**2026-11-12: the final campaign, and the report rewritten from it.**  run_final.sh ran 02:51-03:39 after the depth-3
check (results/final_campaign_2026-11-12.txt; logic 1168c95, kernels D48 accurate_262, R 1110, SW dps7).  Calibration:
409 entries per precision, f32 5 min, f64 13 min; factors f32 SW 1.05 D48 0.62 R336 0.55 R363 0.45 R633 0.60, rho
2.19; f64 0.97 0.72 0.65 0.47 0.64, rho 1.53 (the R/D48 factors identical to before: the errors are deterministic).
Picks (default budget = no budget at all six points): 3456 f32 R363/G6 0.0208 s 1.18x err 0.42x GEMM; 3456 f64
SW+4/R363/G6 0.0695 1.39x 0.73x; 6912 f32 R363+4/R633/G6 0.141 1.38x 0.57x; 6912 f64 R363+2/R633/G6 0.441 1.72x
0.56x; 13824 f32 R336+2/R363/G6 0.925 1.66x 0.52x; 13824 f64 R363+2/R336/G3 3.293 1.90x 0.52x.  Matched time vs
D48+4/D48/G6: 2.5-9.5% faster, 23-33% less error.  Fastest measured: 13824 f64 SW/R363+3/R633/G6 3.238 s 1.94x 0.70x
(Figure 1's plan); 13824 f32 R363+3/D48/G6 0.901 (the pick measured 0.914-0.925: its pipelined calibration entry
predicted 0.891, the largest miss); 6912 f32 SW+4/R363/G6 0.138 (predicted growth 1.02, measured 0.58: outside the
default budget by the depth factor's over-prediction).  Validation: 69/91 predictions within 2%, 88 within 5.5%
(misses: the lone GEMM at 3456 f32 16%, at 13824 f64 once 10%, SW/D48+2/D48/G6 13824 f32 8%); the pick within 3% of
the fastest everywhere, fastest at 2 of 6.  Error model vs exact: plans without SW 0.66-1.12 (growth 0.81-1.23), with
SW 0.74-1.05 in f64, 1.6-1.8x over in f32.  Ternary: one T level 4-5% slower, two 8-11%, cycle 12-17% (one exception,
T336/G 13824 f64 0.98 by min, R336/G there 4.80 vs 5.12 s between the two parts of the run); T363/G and
T363+4/D48/G6 at 13824 f32 sit at 6.2e-6, level with the GEMM's 6.40e-6 (the report had said every T plan is above
it; corrected).  Rect (test_fmm): f64 estimates within 4.3%, f32 6912x6912x3456 D48/G3 7% high (ran faster).
Two fixes: the campaign's crosscheck call lacked --features cbench (copied from run_budget.sh, which had the same
bug), rerun -> results/final_crosscheck_2026-11-12.txt, 26/26 identical (run_final.sh fixed); bench_fmm printed
times to 1 ms, too coarse at 3456 -> bench_impl.h prints %8.4f, the two 3456 runs repeated
(final_campaign_3456_2026-11-12.txt; f32 0.0208 vs 0.0246, f64 0.0695 vs 0.0964).  macOS Storage extensions
(System Settings' storage pane, running since the full disk of 11-11) used about one background core during the run;
the GEMM baselines match earlier runs (13824 f32 1.540 vs 1.565, f64 6.268 vs 6.22-6.30), no sign of interference.
Report (doc/matmul_mixed_levels.tex, 26 pages, Draft 2026-11-12): every table and number from this campaign, the
history removed (no "since November 2", no budget-campaign story; Winograd's programs only as Section 4.4's A/B and
Table 6's screen row), tab:levels keeps only the library's SW row, tab:budget now predicted-vs-measured growth for
the picks and the SW-topped plans, tab:results bolds the fastest plan per size and marks auto, the results table may
take a float page ([tp]: before, it and every later table sat at the end of the document).  Not pushed.

**2026-11-14: faster, first — where the time goes, our own SME kernel, and the GPU as a second engine (f32
1.7-2.0x, same or less error).**  Greg: make the mixed-level multiplier faster first and more accurate second, never
less accurate; his guess was more memory-efficient small schemes and new ways of mixing them.  Three measurements.
(1) The profile (matmul/levels/pass_profile.py, .txt, from the final calibration, and the final campaign's splits).
At 13824 the picks spend 3.7% (f64) and 7.8% (f32) in the top level's passes, and their pipelines run 4-9% above the
GEMM-only time: every pass cost together is 8% (f64) to 15% (f32) of a plan, so no scheme or mixing can gain more
than that at the present depth.  A level's traffic is 3 + s (g1 + g2 + g3) words per n^2 for saving s: it depends on
the scheme only through its saving and the SUM of its grid, and <3x3x6:40> (sum 12, s 0.741) is the best known ratio
of traffic to log-saving (39.6; 4x4:48 41.7; 2x2:7 61.8; 3x3x4:29 51; 5x5:93 48); the accurate schemes have no
operand that is a single block (0 of 40 rows in L and R of the 3x3x6 scheme, 8 of 48 in D48's R), so nothing can be
used in place.  A third level is closed by memory, not by arithmetic: the two-level picks already move about 112 GB (f64)
and 56 GB (f32) through a 130 GB/s memory system, 26% and 46% of its capacity over the run; each further level
triples the pass traffic (3-level f64 351 GB against 2.2-2.6 s of GEMM), and fusing two levels' passes saves 38% of
it only by holding all r1 r2 leaf operands at once.  A level pays when n > 23 w R / B (R the leaf engine's flop/s, B
the bandwidth, w the word): 1400 in f64, 2800 in f32 on the SME units, as measured.
(2) Our own SME leaf (sme_gemm.h, sme_test.c, results/sme_leaf_2026-11-14.txt; Apple clang compiles SME2 with
-mcpu=apple-m4, vectors of 512 bits).  An FMOPA kernel with the A operand kept transposed (no packing at all; the
passes are layout-blind, so one transposition at the top would do) gives Accelerate's results bit for bit (both are
the k-ordered FMA chain) and, in cache, 1.0 TFLOP/s f64 and 4.0 f32 on six threads down to 128-blocks, where
Accelerate falls to 0.87 / 2.8.  As a level's products through memory it is 0.81-0.94x Accelerate at blocks of 384
and up (not tuned: the SME units read from L2, and its blocking is naive) and equal at 256 and below, where both are
bandwidth-bound (a 128-cube f32 product carries 21 flops per byte: 2.8 TFLOP/s at 130 GB/s).  So an open kernel does
not unlock depth; kept as a probe, not in the library.
(3) The GPU as a second engine (gpu_share.m the probe; gpu_leaf.h/.m, leaves GM and GkM, the K16/K32/K64 levels;
build/bench_fmm_gpu, run_gpu_share.sh, results/gpu_share_2026-11-14.txt).  MPS's f32 product is bit for bit
Accelerate's sgemm (known since 10-28), unified memory lets it read and write the library's scratch blocks without a
copy, and it runs beside the SME units without slowing them: a level's products taken from one end by the GEMM
streams and from the other by the GPU (a few per command buffer) run at 7.3-9.1 TFLOP/s on blocks of 1152 and up
against 3.3-3.8 for the streams and 4.0-6.6 for the GPU alone.  Whole plans, f32, exact errors, min of 5-7 rounds:
  3456   pick R363/G6 0.0206 s (err 1.28e-6)          R363/G6M 0.0119 s, the same result        1.73x
  6912   pick R363+4/R633/G6 0.1408 s (2.20e-6)       R363/G6M 0.0712 s, 1.76e-6 (20% less)     1.98x
  13824  pick R336+2/R363/G6 0.982 s (3.34e-6)        R363/G6M 0.5405 s, 2.73e-6 (18% less)     1.82x
         (0.925 s in the final campaign: 1.71x)       R363+4/R336/G6M 0.532 s, 3.33e-6 (same)
against the GPU alone 0.013 / 0.106 / 0.850 s and the GEMM 0.0243 / 0.195 / 1.559 s (2.0x, 2.7x, 2.9x over
Accelerate).  The classical product shared without any level (K32/GM, K64/G6M: strips of rows, in place, the GEMM's
own result) takes 0.0120 / 0.0878 / 0.813 s, so one accurate level still pays from 6912 up, and with a 9 TFLOP/s
leaf the fastest plans have ONE level, which is why the error falls.  Passes now decide: R363+p/R336/G6M at 13824
is 0.739 s with 2 pass threads, 0.621 with 3, 0.532 with 4.  Not done: the planner and calibration for the M
leaves, the library's entry points (regions must be page-aligned to be wrapped), the Rust port, f64 (Metal has
none: f64 stays where it is, within about 8% of its GEMM-only time).  Default build unchanged (test_fmm all ok,
errors of the old plans identical).  Not committed.

**2026-11-14 (later): the GPU leaves integrated; then three questions about speed without more hardware.**  Greg:
commit and integrate; then look for accurate speed-ups without more hardware -- an unknown scheme with a better
ratio than <3x3x6:40>, accurate schemes with more single-block operands, something more inventive than mixing.
INTEGRATION (C only; libfmm_gpu.a, bench_fmm_gpu, test_fmm_gpu; the default build and its cache unchanged, Rust
still identical 26/26).  Calibration kinds GMX / GkMX (a level's products shared with the GPU) and PYkKpPMs/o
(pipelines so shared) in their own file calib5gpu_f32.txt beside the cache, so that builds without the GPU and the
Rust port never see them; the planner adds the leaves GM and G6M on products of 576 and up (below, plans
interpolated between calibrated sizes ran slower than the GEMM: 2048 f32 D48/G6M 0.86x), GPU pipelines with 3 or 4
pass threads (6 were calibrated and dropped: predicted 0.48 s at 13824, ran 0.52-0.57), and the K levels on top for
shapes calibrated exactly; the entry points wrap the scratch once and, for a K plan, the caller's page-aligned
matrices per call (else the best plan without a K level).  Three rules came out of the measurements, all in the
planner: (a) the GPU plans are held to the predicted error of the fastest plan without the GPU (K32/G6M, the
GEMM's own accuracy, had replaced R363/G6M at 3456 for a tie in time); (b) faster first, more accurate second: of
the plans predicted within 2% of the fastest (8% with the GPU, whose plans repeat only to 10-20%: the same plan is
slower right after CPU-only work, and keeping the GPU busy during the first passes changed nothing), one predicted
at least 10% more accurate wins (smaller predicted differences are below the model: it ranked two plans 8% apart
the wrong way round), and of plans predicted equal the one with the more accurate level on top (measured in f64:
R363 over R336 6.40e-15 against 6.72e-15 the other way round at 13824); C and Rust; (c) FMM_GPU=0 plans without
the GPU.  THE PASSES PAID FOR EVERY LINE TWICE.  A plain pass d = a + b moves 208-220 GB/s on this machine with
two threads (probe_nt.c), the fused passes 121-130 (L: 16 blocks in, 48 out) to 155-174 (P: 48 in, 16 out): the
more a pass writes the slower, as if each written line were first read -- which it is: a store to a line not in
the cache fetches it.  Non-temporal stores (STNP) change nothing and strip-mining through L1 buffers loses
10-20% (probe_strip.c), but DC ZVA, which zeroes a 64-byte line without reading it, issued for the output lines
of a 4 KB tile just before the kernel computes it, takes the L passes to 164-168 GB/s (+25-37%) and the P passes
up 4-7%; results identical.  In the library (fmm_impl.h rows(), FMM_ZVA=0 to switch off): the top passes of the
13824 picks fall 17%, plans gain 0.3% in f64 and 2-4% in f32 (A/B alternately, results/pass_probes_2026-11-14.txt).
Recalibrated at 13824 in both precisions and with the GPU; results/zva_gpu_campaign_2026-11-14.txt.  THE PICKS
NOW (min, exact errors; before = the final campaign of 11-12):
  f64  3456  R363/G3 0.0705 s 2.76e-15            (before SW+4/R363/G6 0.0695, 3.47e-15: 20% less error)
       6912  R363+3/R633/G6 0.446 s 3.75e-15      (before R363+2/R633/G6 0.441, the same error)
       13824 R363+4/R336/G3 3.274 s 6.40e-15      (before R363+2/R336/G3 3.293, the same error)
  f32  3456  R363/G6 0.0202 s 1.28e-6             (before 0.0208)
       6912  R363+4/R633/G6 0.136 s 2.20e-6       (before 0.141)
       13824 R363+4/R363/G6 0.906 s 2.46e-6       (before R336+2/R363/G6 0.925, 3.34e-6: 26% less error)
  f32 with the GPU: R363/G6M at all three, 0.012-0.014 / 0.068-0.084 / 0.53 s with 1.28e-6 / 1.76e-6 / 2.73e-6
       (the two-level R336+4/R363/G6M runs 0.49-0.54 s at 13824 with 3.34e-6); the GPU alone 0.013 / 0.109 / 0.83.
Q1, A BETTER SCHEME (matmul/levels/ratio_screen.py, .txt): over the 5,456 formats of Sedoglavic's table
<3x3x6:40> is the best on traffic per unit of saving, T/(1-s) = 45.9, at ANY stream count (4x4x4:48 48.0,
3x4x6:54 51.0, 6x6x12:280 52.7, 6x6x6:153 54.0), and the best saving within 96 streams; to beat it takes a rank
record: <3x3x6:39>, <4x4x4:47> over the rationals or <3x4x6:53> (one below the known rank), <3x3x8:53> or
<4x4x5:59> (two below).  A bounded numerical look (als_rank.py, .txt: regularized alternating least squares
from random starts, 8 minutes on 8 cores) is UNINFORMATIVE: it finds <2x2x2:7> but neither <3x3x3:23> (0 of 90
starts) nor the known <3x3x6:40> (0 of 480), so its 0 of 480 at rank 39 says nothing; a real attempt needs a real
method (Smirnov's ALS with clamping, Levenberg-Marquardt, or a flip-graph search and a lift), not tried.  Q2, SINGLE-BLOCK OPERANDS (single_blocks.py, .txt): the
ranks of a scheme's factors are invariants of its class, only a rank-one factor can be a single block, and at
most g1 g2 (g2 g3) at one point: <3x3x6:40> has 24 rank-one left factors of 40 (8 column and 7 row directions on
a 3x3 grid: at most 9 at once), no rank-one right or output factor at all (every one has rank 3); the 4x4 class
32 of 48 on each side (at most 16; the 262 point already has 8 on the right).  With every one of them free the
passes would move 8% (3x3x6) or 17% (4x4) less, 1-2% of a plan's time, at a point that is not the accurate one.
An alternative basis would make g1 g2 left factors single blocks in any scheme, but its change of basis costs
more traffic than it saves at two levels (6 n^2 against 7.9 n^2 saved only if all levels' bases are applied in
one 162-stream pass).  Q3, MORE INVENTIVE: besides DC ZVA -- the pass threads slow the SME streams in proportion
to the traffic they move (6 f64 streams of 768-cubes: 942 GFLOP/s alone, 663 beside 2 pass threads at 49 GB/s,
465 beside 4 at 78; f32 4070 / 3490 / 3110), not through the cache (non-temporal stores and loads do not help)
and not on the efficiency cores (passes at background quality of service run there at 18 GB/s and cost the
streams nothing; that is enough for the hidden passes of the f64 picks, 17 GB/s on average, but each
sub-problem's passes would take 95% of its GEMM time, and the gain is the 1.5-5% the pipelines lose now; not
built).  Our own SME kernel: parity (above).  The f64 pick's GEMM-only time is 3.0 s of its 3.27: no CPU-side
change can gain more than about 8% at two levels, and a third level needs 351 GB of traffic against 2.2-2.6 s
of GEMM.  What would move f64 is a rank record or hardware; nothing else measured here does.

**Non-dyadic constants cost nothing measurable (2026-11-14; Greg: would a lower-rank scheme with non-dyadic constants be
fast and accurate enough?).**  Test (fastmm/nondyadic.py, run_nondyadic.sh, summarize_nondyadic.py): the
<3x3x6:40> level's direct-sum programs with product k rescaled, S_k by a_k, T_k by b_k, M_k by 1/(a_k b_k): the same
scheme and growth factor, other constants.  Controls a = b = 1 and random powers of two reproduce the direct-sum
build's exact errors digit for digit in all 80 runs (the harness measures the constants and nothing else).  nd3
(a = 3, b = 1/3) and ndr (a_k, b_k random in 1/3, 3/5, 5/7, 7/5, 5/3, 3: all 960 coefficients of the three
programs changed, different constants mixed in every sum), five plans (R336/G, R363/G, R633/G, R336/R363/G,
R363+3/R633/G6), n = 3456 and 6912, f32 and f64, four random instances each, max-norm error against the exact
product: error relative to the dyadic programs, geometric mean over the 20 plan-size-precision cells, nd3 0.994
(cells 0.94-1.05), ndr 1.000 (0.95-1.05); single instances 0.84-1.16, the scatter of a max-norm error.  Pass time
0.999 and 0.996 of the dyadic programs'.  So a scheme's constants being non-dyadic costs neither time nor
accuracy at this resolution (about 5% a cell); what a new scheme pays is its growth factor and its rank.  Scope:
one scheme, uniform inputs, constants within a factor 3 of one, clang's default contraction.  Also noted: the f64
passes of the f32 path (FMM_F64PASS) already exist for the 4x4 level, so "wider accumulation in the passes" is not
a new idea here.  results/nondyadic_2026-11-14.txt, _summary.txt.

**2026-11-15: the paper's campaign on the library as it stands, and the tie rule corrected.**  Campaign
(fastmm/run_final2.sh, results/final_campaign_2026-11-15.txt): a first run under a busy machine
(mediaanalysisd 1.5 cores; f64 GEMM 6.82 s at 13824) was set aside and re-run quiet.  Accelerate's f64 GEMM at
13824 still runs 6.22-7.02 s within one campaign (spot checks 6.99-7.15): the paper's speedups use Accelerate's
best time over the campaign.  THE TIE RULE OF 11-14 WAS BELOW THE ERROR MODEL'S RESOLUTION: it decided three
picks, wrongly at two -- 6912 f32 R336+4/R363/G6 (predicted 11% more accurate, measured 2.44e-6 against the
fastest-predicted R363+4/D48/G6's 2.26e-6), 6912 f64 R363+3/R336/G6 (order rule, 4.16e-15 against R336+2/R363/G6's
3.66e-15) -- and rightly at 13824 f64 (R363+3/R336/G3 6.40e-15 against SW/R336+2/R363/G6 8.68e-15, a predicted gap
of 33%).  The model is good to about 25%: PLAN_TIE_GAIN 0.10 -> 0.25 and the order rule dropped (C and Rust; the
order rule's premise, R363 over R336 at 13824 f64, reverses at 6912 f64).  Picks re-measured on the same
calibration: results/final_campaign_2026-11-15b.txt (run_final2b.sh).
DC ZVA PORTED TO RUST (2026-11-15): rust/src/sys.rs zva_block() (asm! mrs dczid_el0, FMM_ZVA=0 off) and
claim_lines(&mut [T], zb) (asm! dc zva on aligned blocks wholly inside the slice; unit-tested), exec.rs row() tiles
each pass row into 4 KB pieces and claims each output tile before the kernel, as C's rows().  Crosscheck all
identical; Rust vs C best of two: f64 8192 0.797/0.796 s, f32 8192 0.231/0.229, f32 6912x6912x3456 0.076/0.074;
Rust FMM_ZVA=0 1-4% slower (0.814, 0.241, 0.077).  results/rust_zva_2026-11-15.txt (run_rust_zva.sh).

**2026-11-16: the GPU leaves ported to Rust; the crosscheck made real; C built without FMA contraction.**
Rust feature `gpu` (rust/src/gpu.rs, build.rs compiles ../gpu_leaf.m): GM/G6M leaves (streams from the front of a
VecDeque, one GPU submitter from the back in batches of FMM_GPU_FLOPS), K16/K32/K64 on top, pipelines over G6M,
the planner's GPU rules (Planner View {gpu, nok}, 8% window, hold to the fastest non-GPU plan's growth),
calibration kinds GMX/GkMX/PYkKpPM[so]/K in calib5gpu_f32.txt (C's format and split), Pinned page-aligned
buffers wrapped from creation to drop, a caller's matrices wrapped only inside with_attached for one call (else
the plan without a K level, as C's nok).  Tests: a GPU batch = Accelerate bit for bit, refused outside wrapped
regions; R363/G6M, R363/GM, R363+4/R336/G6M, K32/G6M, K64/GM = their CPU plans bit for bit with the GPU's product
counter rising.  THE CROSSCHECKS OF run_rust_zva.sh AND THE FIRST run_rust_gpu.sh WERE HOLLOW: FMM_CALIB_DIR=results
(relative) while the crosscheck runs in rust/, so neither library found the cache and every case was plan G
("predicted - / -").  With an absolute path (run_crosscheck.sh) the plans and predictions matched everywhere but
every plan with an R336 level differed in the last bits: clang's default -ffp-contract=on fused v59 + X*5 in the
R336 P program (PLinOpt's optimized program has one /5 ... *5 statement, the only non-dyadic factor in the
programs) where Rust rounds twice.  Makefile now -ffp-contract=off (and rust/build.rs for ckernels.c).  Then
66/66 identical, default build and GPU build (results/crosscheck_2026-11-16.txt; the failing run's log was
overwritten by the passing one).  Exact errors of the quoted R336 plans without contraction
(results/r336_nocontract_2026-11-16.txt): R363+3/R336/G3 13824 f64 6.40 -> 6.18e-15, R363+4/R336/G6 13824 f32
3.33 -> 3.53e-6, the rest unchanged (R336+4/R363/G6 3.34e-6, R336/G 3.80e-6 / 2.27e-6 / 7.21e-15 / 4.53e-15,
R336+3/R363/G3 6.72e-15, R336+2/R363/G6 3.66e-15, SW/R336+2/R363/G6 8.68e-15); paper updated.  Rust vs C with
the GPU (busy machine, results/rust_gpu_2026-11-16.txt): 3456 0.0155-0.0160 / 0.0151-0.0188 s, 6912
0.087-0.099 / 0.084-0.093, 13824 R363+4/R336/G6M 0.611-0.628 / 0.559-0.580 (Rust 5-10% slower; not chased).
Also: the ternary trial's f64 rows rerun against the exact product (run_t42_exact64.sh,
results/t42_exact64_2026-11-16.txt): T 2.5-4.3x R's error, every T plan above the GEMM's in f64.

2026-11-16 (late): BADLY SCALED INPUTS.  The paper's error (max |C - C_exact| / max |C_exact| on uniform [-1,1))
cannot see the componentwise error of Strassen-type schemes.  bench_impl.h: FMM_INPUT (nonneg, outer:s,
outerp:s, inner:s, innerp:s, cross:s, entry:s), the componentwise error cw = max |C - C_exact| / (|A||B|)
next to err64, FMM_PRESCALE (1 bench copies, 2 library separate passes, 3 library folded into the top level's
passes), FMM_HASH.  run_scaled_inputs.sh -> results/scaled_inputs_2026-11-16.txt (6912 every level, 13824
default plans, f32+f64).  GEMM cw ~4e-7 / 7e-16 throughout.  Default plans unscaled: outer:6 cw 658 (f32) /
1.2e-6 (f64) with err64 BELOW the GEMM's; inner:6 err64 0.10 / 2.0e-10 (GEMM 6e-6 / 1.2e-14); cross:6 cw 0.10
/ 2e-10; entry:6 harmless.  Prescaling (power-of-two outside + inside, Ballard et al.) restores outer and inner
to the GEMM's level in both precisions; cross unchanged (no diagonal scaling helps).  nonneg [0,1): f64 6912
default plan 1.27e-14 vs GEMM 1.18e-14 -- above the GEMM in the paper's own metric; single D48/R336 levels above
it in f32.  Prescaling uniform f32 data costs accuracy (13824 3.3 -> 5.8e-6: rows whose max rounds to 1.0f get
factor 1, the rest 2); skip factors when the range is small -- not done.  Library: fmm_impl.h exec_prescaled
(mode 1 separate, 2 folded: L/R scale each 4 KB tile into an L1 buffer, P unscales the tile it just wrote),
bit-identical to each other and to the bench's copies (hashes, seven plans, both precisions, 1152).  Timing
(run_prescale_timing.sh -> results/prescale_timing_2026-11-16.txt, min of 2 rounds; factors inside the timed
run): 6912 f32 +8.7% separate / +5.3% folded (speedup 1.43 -> 1.32 / 1.36), 6912 f64 +4.7 / +2.9% (1.73 ->
1.65 / 1.68), 13824 f32 +6.0 / +3.1% (1.72 -> 1.62 / 1.67), 13824 f64 +2.2 / +1.2% (1.92 -> 1.88 / 1.90).
Most of the folded cost is the factors (two reads each of A and B).  Not in the public API yet.  Paper updated 2026-11-17 (Section "Badly scaled inputs", Tables scaled/prescale,
abstract, intro, discussion and value claims qualified).

2026-11-17: HEAD TO HEAD WITH ESSL's _GEMMS.  ESSL is closed and Power-only, so gemms_impl.h implements its
published algorithm: Winograd's variant (15 block additions), up to four halving levels, conventional unfused
schedule (two temporaries per level, Douglas et al. GEMMW / Boyer et al. Table 1), each addition a parallel pass,
each product one Accelerate call, last-level U6/U1 folded into the GEMM's beta.  Bench method gemms:L.
run_essl_gemms.sh -> results/essl_gemms_2026-11-17.txt, every depth measured, ESSL credited with its best.
Uniform inputs (same interleaved run): best ESSL depth 1 at 3456-6912 f32, 2 at 8192-13824 f32 and 6912-8192 f64,
3 at 13824 f64; ESSL 0.96-1.28x over the GEMM with 1.44-4.89x its error; our default plan 1.25-1.91x with
0.42-0.79x; ours vs ESSL 1.26-1.62x faster with 1.9-9.7x less error at every size and precision.  Scaled inputs
at 6912 (ESSL every depth): outer:6 ESSL also fails componentwise (f32 cw 0.25 / 142 / 3.6e3 / 1.1e4 at 1-4
levels vs our 1.0e3; f64 5e-10 / 3.4e-7 / 5.8e-6 / 2.5e-5 vs our 1.3e-6) -- one Winograd level beats our
two-level plan componentwise unprescaled; inner:6 ESSL 1 level 4e-3 (f32) vs ours 8e-2, 2 levels ~ ours;
cross:6 ours better than every ESSL depth (f32 0.10 vs 0.42-2.5).  With prescaling ours is best on outer/inner
(f32 outer cw 3.3e-7 vs 7e-7..6e-6).  nonneg: ESSL at 2-4 levels BEATS both us and the GEMM (f64 gemms:2
6.1e-15, gemms:4 2.6e-15 vs ours 1.27e-14, GEMM 1.18e-14; f32 gemms:4 1.2e-6 vs ours 4.2e-6) -- shorter leaf
accumulations without cancellation; worth understanding.  BUG FOUND: FMM_REFCACHE's key lacked FMM_INPUT, so a
scaled run with the cache read the uniform reference (all methods identical err64); key fixed in bench_impl.h,
part 2 rerun; the 2026-11-16 study ran with the cache unset and stands.  In the paper 2026-11-17: Section 6.1
"Against ESSL's Strassen-Winograd" (Tables essl, essl-scaled), abstract, contributions, related work, value.

2026-11-25: AGAINST FFLAS-FFPACK (its GitHub master 06aec3f; report doc/matmul_fastmm_vs_fflas.pdf, 18 pages; the
library is called "mixed" there).  fastmm/ffpack/: ffgen.h (integer inputs, balanced residues mod p, and
hashes of the rounded result so that two programs can be shown to return the same product), ffbench.C (fgemm over
ZRing / ModularBalanced, float and double, Winograd levels 0-3 and the library's own choice), fmmbench.c (mixed,
Accelerate, Metal's GEMM alone), run_ffpack.sh -> results/ffpack_campaign_2026-11-25.txt, summarize.py (checks, then
the report's tables and plots).  29 shapes up to 13824 (13 squares, 7 rectangles in f32; 6 + 3 in f64), min of 3-5.
Every program the same exact product.  CPU: mixed 1.17-1.63x (f32, smallest dimension >= 3456) and 1.40-1.68x
(f64) faster than FFLAS-FFPACK at its best number of Winograd levels (0 or 1 in f32, 1-2 in f64); its default
thresholds make it 1.1-3.1x SLOWER than the plain GEMM here; its OpenMP parallel fgemm is no faster than the
sequential one over threaded Accelerate.  It has no GPU path (CUDA check commented out, a cuBLAS branch of 2019) and
no Arm SIMD.  OUR FORK (fflas-ffpack-apple-silicon.patch, 600 lines on master, local only): a Metal backend at the
one place fgemm calls sgemm (the product in strips of rows, the GPU from the top and Accelerate from the bottom, the
operands' pages wrapped without copies) and streaming-SVE kernels for the additions.  Fork + Metal is 1.7-2.6x
faster than upstream's best and LEVEL with mixed's GPU plans (0.86-1.12x) except at 13824 (mixed 1.35x): with the
GPU most of the gain is in sharing the classical product.  SME additions: 1.4-1.6x faster only on rows that are
64-byte aligned whole vectors, slower otherwise (masked tails 3-8x slower inside Winograd's recursion), so the
wrappers send only those; 0-8% at the best level; SSVE modular reduction slower than NEON (28 vs 58 GB/s), not
hooked.  Mixed on integers: exact integers without rounding in 43 of 49 runs (D48 / R363 / R633: dyadic programs),
within 0.22 of them with SW (Q(sqrt 3)) or R336 (/5), so exact after rounding, not guaranteed.  Real inputs
(run_real.sh): ZRing<float> multiplies them too; each Winograd level multiplies the error 1.5-2x, mixed has
0.35-0.60 of the GEMM's.  FOLLOW-UP (run_autotune.sh, run_extra.sh): FFLAS-FFPACK's own tuner sets the double
thresholds to 3136 / 3584 (then within 4% of its best level; mixed 1.41-1.73x faster) and finds none for float
below its limit of 4000; integer-storage fields (int32, int64) go through the float BLAS with conversions,
1.6-6x slower.  Seen on the way: Accelerate's GEMM at 13824 has a fast and a slow mode per process (1.55 / 1.82 s
f32, 6.2 / 7.2 s f64).  Mixed-levels report the same day: "What the comparison does not say" (the 1.21-1.54x
against Strassen-Winograd is against a conventional implementation; one D48 level and two fused 2x2 levels are
within 1-5%).

- **2026-12-04 — 16-bit prefill in mlx-lm, and the agenda for peak memory.**  The fused Metal levels inside
  mlx-lm's Linear layers (lowp/mlx_prefill.py, commit 0c5c03a) make Qwen3-8B-Base BF16 prefill 1.11-1.17x faster
  with D48+peel (perplexity +0.002, in noise), 1.05-1.09x more than DropSW's dense BF16 and 1.05x more than its best
  FP16; but peak memory rises 1.3-2.8 GB (8-15%) against DropSW's 0.2-1.1 GB, because one batched GEMM holds all r
  products at once (r/g^2 x the output: 1.75 for W, 3 for D48 and two 2x2 levels, 5.25 for D48/SWd).
  AGENDA (Greg, 2026-12-04): perform better with limited or no extra peak memory.
  (a) Products in groups: split the r products into G groups, each a batched GEMM followed by an accumulating
      product pass into the output, so the products array shrinks to r/(G g^2) x the output; measure speed and
      peak memory against G.  [started 2026-12-04]  DONE as row x column groups (Fused.linear mg x ng; MLX
      kernels cannot update in place, so the scheme runs per group of C and writes into a preallocated C, one
      rounding per output kept; each group mx.eval'd, since MLX frees a group's buffers only when its command buffer
      ends - without that, grouping saved nothing).  One call, D48 at 8192x4096x12288: 1.215x / +1108 MB over MLX's
      call ungrouped, 1.145x / +302 MB in 4x2, 1.084x / +126 MB in 8x4; grouping alone costs 3-4% (zero-fill and
      slice copy).  Qwen3-8B prefill with a per-call budget (results/mlx_prefill_mem_qwen3-8b-base_2026-12-04*),
      speedup / extra peak over the unmodified model at 2048, 4096, 8192, 16384 tokens: no budget 1.106-1.167x /
      +1.3-2.8 GB; ~512 MB 1.104 / 1.088 / 1.102 / 1.064x at +1.31 / +0.62 / +0.57 / +0.38 GB; ~256 MB 1.016 /
      1.053 / 1.033 / 1.037x at +0.34 / -0.02 / +0.06 / +0.00 GB; ~128 MB ~1.00x.  DropSW: 1.06-1.08x at +0.2-0.8
      GB (BF16).  Lesson: the per-call budget is a poor proxy for the model's peak - ungrouped calls (no eval)
      cost the model 2.5x their isolated extra (lazy graph holds several layers' buffers), grouped calls with
      their evals cost less than isolated.  Next: mx.eval after every fused call, and budget the model's peak.
      Then (same day): "+eval" (mx.eval after every fused call) frees each layer's buffers but stalls the GPU
      (~1.3 ms x 252 calls; 1.036x / +0.17 GB at 2048, 1.127x / +1.13 GB at 8192); "+aeval" (mx.async_eval)
      saves nothing (the CPU runs ahead); MLX's own memory limit ("@X": set_memory_limit = C's peak + X GB; past
      it MLX's eval waits for queued work instead of draining) gives the best curve: @0.5 1.086 / 1.149 / 1.123 /
      1.125x at +0.81 / +0.80 / +1.09 / +0.80 GB (2048 / 4096 / 8192 / 16384 tokens), @0 1.089x at +0.29 (4096)
      and 1.115x at +0.30 (16384); one ungrouped D48 call (~0.9 GB at 8192) is a floor no limit goes below, so
      there groups help (~512@0.25: 1.097x at +0.49).  Against DropSW at its own extra memory: ahead from 4096
      up (4096: 1.089x at +0.29 vs its BF16 1.071x at +0.2 / FP16 1.101x at +0.5; 8192: 1.097x at +0.49 vs BF16
      1.076x at +0.8), behind at 2048 (1.063x at +0.55 vs 1.058x at +0.3).  Results:
      results/mlx_prefill_{mem,eval,limit}_qwen3-8b-base_2026-12-04*.
  (b) A planner that mixes in the 3x3x6 cycle (R336/R363/R633, Tichavsky's Decomposition A) and other levels per
      layer shape, choosing for speed under a peak-memory budget.
      DONE 2026-12-04.  mlx_fused takes rectangular levels <m x k x n> (Kronecker composition of any mix) and pads
      any side the grid does not divide inside the kernels (reads past the edge as zero, no writes there; blocks
      rounded up to 32 rows/columns - 2% faster than leftover rows by MLX plus a concatenation).  Qwen3's sides are
      4096 = 2^12 and 12288 = 3 x 2^12, so every R level is padded on at least two sides (0.8% each).  One call,
      speedup / extra MB / BF16 error over MLX's: 8192x4096x12288 D48 1.212 / 1108 / 4.9, R336 1.206 / 980 / 4.0;
      8192x12288x4096 D48 1.225 / 1107 / 4.9, R363 1.221 / 979 / 4.0; square 4096 layers R 5-7% behind D48;
      two-level R/W and W/R lose (10x error, memory).  mlx_prefill planner: arm "auto" picks per shape among
      --auto plans (D48, W/W, SWd/SWd, R336, R363, R633) and groupings, the fastest within the per-call budget
      "~MB" and the error cap "^E" (BF16 error over MLX's, Gaussian inputs).  Qwen3-8B prefill
      (results/mlx_prefill_auto_*): auto+peel = D48+peel (it picks D48, ties within noise: 1.106 / 1.157 / 1.165 /
      1.127x); auto+peel^4.5 (R336 on up/gate and q/o, R363 on down, k/v native) 1.084 / 1.122 / 1.149 / 1.104x
      at 0.24-0.48 GB less peak than D48; under ~512@0.25 the planner picks grouped D48 (and W/W once: the speed
      pick ignores error unless capped).  Perplexity (32 x 2048): D48+peel +0.0023 [-0.0008, +0.0054], R336+peel
      +0.0016, R363+peel +0.0054, auto+peel^4.5 +0.0065 [+0.0018, +0.0112]; KL from the BF16 model 2.61e-3 (D48)
      against 2.46-2.50e-3 (R levels): the R levels' lower error shows in KL, not in perplexity's noisy mean.
      Verdict: on power-of-two LLM shapes the 3x3x6 levels do not beat D48 on speed (padding eats their 1.2%
      fewer products); they trade ~1.5-3% speed for ~20% lower error and ~12% less per-call memory on MLP layers.
      They should pay on sides with a factor 3 (e.g. M = 3 x 2^k prefill steps, 12288-wide layers in both K and N).
  (c) Search for schemes that improve the speed / peak-memory trade-off (few products per output block, product
      passes that can stream, low expansion r/(mn) of the factors).
      DONE 2026-12-04 for the three-pass design.  Cost model (lowp/scheme_model.py, fitted to 164 single calls,
      rms 3.5%): t = 0.924 rho t_mlx + bytes / 102 GB/s, bytes = 2 (A + W + C) + the factors and products, and
      the factors and products are rho (n A + m W + k C) - exactly the call's extra peak memory.  So extra pass
      time and extra memory are one quantity, and a format <m x k x n : r> pays only where (1 - rho) 0.924 t_mlx
      exceeds rho (n A + m W + k C) / BW.  Ranking every orientation of every format of Perminov's catalog
      (best rank over ZT/Z/Q, max side 16) on Qwen3's shapes: the frontier is D48 and the matching <3x3x6:40>
      orientation; larger formats keep fewer products (4x8x8:180 0.703, 8x8x8:336 0.656) but their factors
      grow faster.  Checked by measurement (lowp/pm_levels.py: catalog ZT schemes in every orientation, exact
      integer check, schemes/pm/; mlx_onecall.py; results/mlx_onecall_catalog_*): model within 2-7%; best catalog
      level PM8x4x8 1.229x at 1510 MB vs D48 1.222x at 1108 MB (8192x4096x12288), PM4x8x8 1.220x vs 1.209x on
      down; BF16 error 6.1x (2x4x4:26), 8.1x (2x4x8:51), 11.8x (4x4x8:96), 14.0x (8x8x8:343), 18.3x (4x8x8:180)
      against D48 4.9x and R 4.0x.  Low-memory formats lose to grouped D48 (PM4x2x4 1.161x at 873 MB vs D48 4x1
      1.174x at 554 MB).  No prefill run: nothing qualified.  Larger formats pay only if the passes stop writing
      the factors and products: form each factor tile while the GEMM loads A and W, and add products into C in
      its epilogue (a custom Metal GEMM); then t ~ rho t_mlx / e for a GEMM e times MLX's speed, e.g. at e =
      0.85: D48 1.13x, 8x8x8:336 1.30x, 16x16x16:2237 1.56x, with no extra memory - if the extra tile loads
      (nnz per factor) do not make the GEMM bandwidth-bound.
      TRIED 2026-12-04 (lowp/mlx_stream.py, results/mlx_stream_bf16_2026-12-04.txt): NEGATIVE.  MLX's steel GEMM
      headers ship with the Python package (mlx/include); inlined into mx.fast.metal_kernel, the plain kernel
      (64x64x16 tiles, 2x2 simdgroups) is bit-identical to A @ W^T at the same speed (110.7 vs 111.2 ms).  With
      each factor tile formed in the tile load (coefficients x the A / W blocks, FP32 sum, one BF16 rounding),
      the GEMM is cache-bandwidth bound: every extra term costs ~19% of its time, because each operand tile is
      loaded once per tile of the other operand, times its terms (D48 streamed: 123 GB of tile loads at 480
      GB/s).  8192x4096x12288: W (2 + 2 terms per factor) 129 ms against 96 ms batched, W/W (4 + 4) 171 vs 85,
      D48 (5.5 + 7.2) 256 vs 83.  Products into C in the epilogue are worse still (each product feeds several
      blocks of C, read-modify-write in FP32).  On this GPU, writing the factors once (the fused passes) is the
      cheaper side of the trade; don't redo without a design that shares a factor tile across many output tiles.
  (d) Offload part of the products to the CPU's SME units while the GPU runs the rest (Greg, 2026-12-04).  During
      the GPU prefill the CPU sits idle (python ~2.5% of a core, GPU 100% busy); in f32, sharing products between
      SME and the GPU was 1.5-2.0x faster at equal error (gpu-shared leaves, 2026-11-16).  Open: SME's BF16 rate
      (BFMOPA) against the GPU's ~7.4 TFLOP/s, both drawing on the same memory bandwidth (the passes already run
      at ~150 GB/s), and handing groups of products between them inside mlx-lm.
      DONE 2026-12-04 as a row split (mlx_prefill "+cpu"): the first mc rows of A go to MLX's CPU stream
      (mx.matmul on mx.cpu, BF16; 3.3 TFLOP/s alone at 2048x4096x4096 against the GPU's 7.3), the GPU runs the
      rest at the same time, and the tune step picks mc per shape (about 31% of the rows for MLX's product,
      25-28% under D48).  Single calls: 1.38-1.54x (MLX's product on the GPU part), 1.36-1.62x (D48 on it).
      ORDER MATTERS: the CPU part must be built first and entirely on the CPU stream (slice and transpose
      too); built after the GPU part, or with its slice on the GPU stream, it waits for the GPU's command
      buffer and the two run one after the other (D48 at 2048x4096x4096: 14.0 ms against 7.5).
      Qwen3-8B prefill (results/mlx_prefill_cpu_*, mlx_prefill_cpueval_*): C+cpu 1.258 / 1.315 / 1.286 / 1.205x
      at 2048 / 4096 / 8192 / 16384 tokens with +0.04-0.42 GB peak (only the join of the two parts);
      C+cpu+eval 1.217 / 1.238x (2048 / 8192) at -0.35 / -0.05 GB, i.e. below the unmodified model's peak;
      D48+peel+cpu+eval 1.226 / 1.302x at +0.13 / +0.91 GB; D48+peel+cpu lazy only 1.01x at 2048.  Perplexity
      C+cpu +0.0010 [-0.0026, +0.0045], KL 1.88e-3 (the CPU's BF16 product alone has 1.22x MLX's GPU error,
      the split 1.07x).  The best fast arm now uses no scheme: the CPU's matrix units were the unused engine,
      as the GPU was for the f32 plans (gpu-shared leaves, 2026-11-14).  Open: the CPU sits idle during
      attention and the other GPU-only steps; a split inside attention, or of the output head, is untried.
      4-BIT AND DECODE (2026-12-05, Greg: "Measure the split on a 4-bit model and on decode").  Qwen3-8B-Base
      quantized locally (mlx_lm convert -q, 4 bits, groups of 64; ~/models/Qwen3-8B-Base-4bit).  MLX's CPU
      kernels for packed weights are unusable (quantized_matmul 3.3 GFLOP/s; dequantize 25 ms for 4096x4096),
      so the GPU unpacks the layer's weights to BF16, the copy is evaluated, then the CPU multiplies its rows
      by it while the GPU runs its 4-bit product (mlx_prefill QuantizedLinear patch; lowp/mlx_cpu_q4.py,
      results/mlx_cpu_q4_2026-12-05.txt: single calls 1.14-1.43x; without evaluating the copy first the parts
      often serialized, 0.67-0.78x).  Prefill (results/mlx_prefill_cpu{,_ppl}_qwen3-8b-base-4bit_2026-12-05.txt):
      C+cpu+eval 1.176 / 1.221 / 1.249 / 1.159x at 2048 / 4096 / 8192 / 16384 tokens, peak -0.36 to +0.05 GB;
      lazy C+cpu 1.13-1.23x but +13 GB (every layer's BF16 copy alive to the end), so 4-bit splits now always
      evaluate.  Perplexity 9.2519 -> 9.2550 (+0.0031 [-0.0009, +0.0071]), KL 1.90e-3.
      DECODE: NEGATIVE (lowp/mlx_cpu_decode.py, results/mlx_cpu_decode_2026-12-05.txt).  One-row products are
      bandwidth bound and the GPU alone already streams the weights at 231-241 GB/s of the chip's ~273; giving
      the CPU 5% of the output columns costs 22% (BF16), 2% of them costs 5.8x (4-bit, MLX's CPU kernel).
      GENERATION AFTER A SPLIT PREFILL (Greg: "Run the 200-token check"; mlx_prefill gencheck,
      results/mlx_gencheck_cpu_qwen3-8b-base{,-4bit}_2026-12-05.txt): 8 WikiText-2 prompts x 2048 and 8192 tokens;
      the unmodified model generates 200 tokens greedily, C+cpu prefills the same prompt and is fed those tokens
      (decode steps stay MLX's own).  KL per step from the unmodified model: BF16 mean 1.51e-3 (max 2.9e-2),
      4-bit 1.21e-3 (max 2.1e-2), the same size as the prefill perplexity runs' 1.9e-3; top-1 agreement 98.6% /
      98.9%; it does NOT grow with the step (BF16 1.2-2.3e-3 over steps 1-10 down to 1.2-1.5e-3 over 101-200;
      4-bit 1.6-1.8e-3 down to 0.8e-3).  Disagreements are near-ties: the first comes at step 6-153 or never
      (5 of 32 runs).  Measured decode: 66-70 ms/token BF16, 21-25 ms/token 4-bit.
      SPECULATIVE DECODING (2026-12-07, Greg picked it from five ideas; lowp/mlx_specdec.py,
      results/mlx_specdec_*_2026-12-07.txt).  Decode is bandwidth bound, so one read of the weights can check
      several tokens: Qwen3-0.6B-Base (BF16, already in ~/models) drafts k tokens, the 8B model checks them in
      one pass of k + 1 rows (mlx-lm's speculative_generate_step; greedy; context 2048; 8 WikiText-2 prompts
      x 200 tokens).
      Pass time against rows (rows): BF16 65.6 ms for 1 row, +3% at 4, +14% at 8, +27% at 12, then a jump to
      2.06x at 16 rows (keep k <= 14).  4-bit 20.8 ms for 1 row, already 1.41x at 4 and 1.59x at 8, 2.5x at 12.
      Draft step 7.85 ms on the GPU (overhead bound, 28 layers), 72 ms on MLX's CPU stream: a CPU draft is out.
      Fixed k (gen), BF16: 65.1 ms/token without a draft; 1.64 / 2.03 / 2.26 / 2.31 / 2.18 / 2.27 / 2.03 / 1.82x
      at k = 1 / 2 / 3 / 4 / 6 / 8 / 11 / 14 (k = 4: 28.4 ms/token, 72% of tokens from the draft, 1.87-2.63x over
      the prompts).  4-bit: 20.1 ms/token; 1.15 / 1.12 / 1.13 / 1.11 / 1.01 / 0.80x at k = 1 / 2 / 3 / 4 / 6 / 8.
      Adaptive draft length (our spec_adaptive loop, arms tauT: stop after the first draft token whose draft
      probability is below T, at most 14): BF16 best T = 0.5, 2.53x (25.9 ms/token, 1.94-3.36x) against fixed
      k = 4's 2.30x in the same run; 4-bit best T = 0.7, 1.34x (14.9 ms/token, 1.06-1.49x, never slower)
      against 1.10x.  The loop's per-step wait costs ~6% at 14 drafts (T = 0: 39.1 against mlx-lm's 36.9 ms).
      SAME OUTPUT? Not token for token: every BF16 run leaves the no-draft output somewhere in steps 13-198.
      margin check (speculative output fed back one row at a time): 38 of 3200 tokens (1.2%) are not the
      one-row pass's best token; 18 are exact ties and the rest lie 0.125 or 0.25 nats below (one or two steps
      of the BF16 logits' resolution).  So: near-ties between a pass of one row and a pass of several, the same
      size as the CPU split's 98.6% top-1 agreement; the BF16 logits themselves tie exactly ~0.6% of steps.
      CHEAPER DRAFT (same day, Greg: "Try cheaper draft").  Correction: the draft step is NOT overhead bound.
      Of its 7.9 ms (context 2048) the graph build is 0.5 ms; the rest is the GPU reading the 1.19 GB of BF16
      weights (head alone 1.5 ms, 14 of 28 blocks 3.5 ms; context 64: 6.7 ms).  So the cheaper draft is a
      smaller one: Qwen3-0.6B-Base-4bit (mlx_lm convert -q, 4 bits, groups of 64, 0.34 GB, made locally):
      4.3 ms per step (3.1 ms at context 64), and its guesses are as good (k = 4: 70.0% of tokens from the
      draft against 71.6%).  results/mlx_specdec_draft4*_2026-12-07.txt:
        4-bit target: fixed k = 1 / 2 / 3 / 4: 1.31 / 1.37 / 1.41 / 1.42x; adaptive T = 0.5 / 0.7 / 0.9:
          1.61 / 1.70 / 1.50x (T = 0.7: 12.2 ms/token against 20.5, 1.25-1.97x over the prompts).
        BF16 target: fixed k = 4 / 6: 2.54 / 2.38x; adaptive T = 0.3 / 0.5 / 0.7: 2.69 / 2.59 / 2.65x
          (24.6-25.8 ms/token against 65.4).
        Draft sees only the last 256 prompt tokens (--draft-ctx 256, 4-bit target): 1.80 / 1.65 / 1.53x at
          T = 0.5 / 0.7 / 0.9 -- no clear gain over the full context (the order of T = 0.5 and 0.7 flips; 8
          prompts cannot separate them).
        NEGATIVE: the draft cut to its first 20 of 28 blocks (--draft-layers 20): 14% of tokens from the
          draft, 0.74-0.90x.  An untrained early exit does not guess well enough.
      Open: sampling (temperature > 0) is untested; prompts other than WikiText; a threshold T chosen on more
      than 8 prompts.
      TERNARY MODELS (2026-12-07, Greg: can faster schemes be found for 1.58-bit models?).  BitNet b1.58 2B
      (downloaded with Greg's permission, ~/models/bitnet-b1.58-2B-4T): every Linear is a ternary matrix times
      8-bit activations, so the cost is additions, not multiplications; bilinear schemes do not apply, straight-
      line-program tools do.  src/bin/ternadd.rs + ternary/ (README has the table): tables over groups of
      7 columns cut the additions 3.6x on the MLP matrices (10.3 M -> 2.9 M), 2.7-2.8x on attention's; a greedy
      shared-pair search inside groups of up to 256 columns does not beat them.  NEGATIVE for structure: the
      trained weights share no more than their own shuffled copy (0.3% on the MLP, 4-5% on q and on layer 0).
      Time is not measured; an indexed load per output and group is unlikely to beat plain SIMD sums.

      EXACT INTEGER SCHEMES FOR TERNARY PREFILL (2026-12-07, Greg: try them).  At prefill a BitLinear call is an
      integer matrix product, 8-bit activations (M x K) times ternary W^T, and FP32 accumulation holds integers
      below 2^24, so a scheme with dyadic coefficients is EXACT when (K/k) max|left factor| max|right factor| <
      2^24: its output is bit for bit the classical product, at no accuracy cost (the same D48 costs 4.9x the
      cubic error on BF16 data).  lowp/mlx_exact.py: the levels' programs scaled to integers, three Metal passes
      with integer registers (order of additions cannot matter), factors in FP16 (integers up to 2048), products
      through MLX's steel GEMM with an FP32 output, last pass to FP32 (exact) or BF16 (the exact result rounded
      once = MLX's dense BF16 GEMM bit for bit).  results/mlx_exact_*_2026-12-07.txt (M4 Pro GPU, MLX 0.32.5):
      - Bounds (worst case, |a| <= 128): S exact to K = 65534, S/S 32764, S/S/S 16376, W/W 6472, D48 3640,
        D48/S 1816.  BitNet 2B has K = 2560 (D48 proved) and 6912 (down: D48 only by a certificate on A's row
        sums <= 233016, which Gaussian-like rows pass and full-range rows fail; S/S proved).
      - Check: every arm that the bound or the certificate covers is exact on layers 0, 14, 29 for Gaussian,
        full-range and saturated activations; the checker can fail (W/W at K = 6912 on its own adversary is off
        by 32; dense BF16 with an FP32 reference is off by 16-1001).  D48 was never seen inexact, bound or not.
      - Time, BitNet 2B shapes against MLX's dense BF16 GEMM (7.3 TFLOP/s): D48, BF16 output, 1.06x (gate
        6912x2560), 1.10x (down), 1.04x (q) at 2048 tokens; 1.10 / 1.13 / 1.05x at 4096.  S/S is 1-2 points
        behind, S/S/S loses at these sizes (its last pass reads 343 streams).  FP32 factors lose (0.84-0.94x):
        the 16-bit factors are what pays.  Summed over a layer's calls: ~1.06x at 2048 tokens, ~1.10x at 4096
        (not measured in a whole model).
      - Larger ternary shapes (random weights): D48 1.11-1.14x at 2048 rows of 4096x12288 / 12288x4096 /
        8192x8192, 1.17-1.22x at 8192 rows; S/S (proved exact there, D48 is not) 1.09-1.20x.
      - The gain is small because the model is small (the GEMM's saving grows with K, the passes do not) and
        the products need 32 bits (twice the BF16 pipeline's product traffic).
      - BY-PRODUCT, larger than the schemes: mlx-lm's BitLinear kernel (packed weights, no tiling) runs prefill
        at 1.07 TFLOP/s; MLX's dense GEMM on the unpacked weights is 6.8x faster, and still 6.7x when the
        weights are stored as int8 and cast to BF16 in every call (U:bf16).  Not yet tried in the whole model.
      - Not done: real BitNet activations (no tokenizer on disk; mlx-lm's BitNet also skips the 8-bit activation
        quantizer, so its products are float x ternary), the whole model, a CPU+GPU row split (Accelerate's
        FP32 GEMM is exact too, 3.2 TFLOP/s), integer matrix kernels on the CPU.
      WHOLE-MODEL BITNET PREFILL (2026-12-08, Greg: measure it).  lowp/mlx_bitnet_prefill.py loads BitNet b1.58
      2B through mlx-lm and swaps the 210 ternary layers; one prefill = the 30 layers on T random token ids and
      the last token's logits (no KV cache object, no tokenizer).  results/mlx_bitnet_prefill_*_2026-12-08.txt
      (M4 Pro GPU, MLX 0.32.5, 5 interleaved rounds, least time):
        tokens  mlx-lm      dense (BF16)   dense-i8   act8+dense   act8+D48   act8+D48+rc
         512    2011 ms     314 (6.40x)    343        339          387        328
        1024    4029        625 (6.45x)    658        673          711        649
        2048    8105       1289 (6.29x)   1331       1394         1364       1292
        4096   16425       2773 (5.92x)   2843       3002         2836       2756
      - DENSE PRODUCTS: 5.9-6.5x faster than mlx-lm's packed kernel in the whole model (253 -> 1589 tokens/s at
        2048), 5.8-6.1x with int8 weights cast in every call.  Ternary weights take 3.88 GB in BF16, 1.94 GB in
        int8, 0.49 GB packed.  Outputs agree with mlx-lm's to rounding level: top-1 agreement 97%, mean KL
        3-5e-4 nats, the same distance as between the two dense arms (which differ only in where the weight
        scale rounds).  The single-call ratio (6.8x) carries over because the linears are ~92% of the dense
        model's time.
      - 8-BIT ACTIVATIONS (the trained model's per-token quantizer, which mlx-lm leaves out) cost 7.5% on top
        of dense, with the quantizer and the rescale each fused to one pass (mx.compile; unfused 15%).  Against
        mlx-lm's float activations on random ids: top-1 agreement 90-93%, KL 4e-3 nats (10x the rounding level;
        random ids, so a weak measure of what mlx-lm's shortcut costs).
      - EXACT SCHEMES IN THE WHOLE MODEL (D48 on q, o, gate, up, down; k, v dense, 640 outputs): logits bit
        for bit equal to act8+dense at 512 and 2048 tokens.  down_proj (K = 6912) ran D48 on the row-sum
        certificate in all 150 checked calls: largest row sum 131158 against the limit 233016, no fallback to
        S/S.  Time against act8+dense: 0.88x (512), 0.95x (1024), 1.02x (2048), 1.06x (4096); with the right
        factors of W kept (+rc, 13.1 GB in FP16): 1.03x, 1.04x, 1.08x, 1.09x.  The single-call estimate
        (1.06x / 1.10x) is reached only with the kept factors; per-call right passes, the certificate's
        synchronisation and the unchanged attention, norms and quantizer take the rest.
      - Verdict: for this model the dense product is the result (6x); the scheme adds 2-9% at 2048+ tokens and
        loses below ~1500 without kept factors.  Not done: real text (tokenizer), generation through
        mlx-lm's generate with the swapped layers.
      - WAS THE 6x KNOWN? (Greg, 2026-12-08.)  Not found reported: ml-explore/mlx-lm PR 219 (the kernel; its
        timings are generation with short prompts, prompt speeds 135-162 tokens/s; the merging maintainer:
        "isn't particularly optimized"), issue 1966 (ternary mode proposal, Oct 2026: comments state that
        decode is bandwidth-bound and batches >= 32 are compute-bound GEMM), PR 609 (closed).  The kernel source
        on main (mlx_lm/kernels/bitlinear.py since the Nov 2026 layout change) equals release 0.32.2.  One
        web search, nothing.  So: the principle is known, the measurement and the fix are not upstream.
      - NO EXTRA MEMORY: UNPACK PER CALL, HYBRID WITH mlx-lm's KERNEL (2026-12-08, Greg: build it).  Arm
        `unpack`: one Metal pass per call writes W s_w in BF16 from the packed weights, then the dense GEMM;
        logits bit for bit those of `dense`.  The pass costs a fixed 21 ms per forward (4.2 GB written, ~200
        GB/s).  Arm `hybrid12`: mlx-lm's kernel below 12 rows, unpack from 12 up.
        results/mlx_bitnet_prefill_unpack_2026-12-08.txt:
          rows     1     2     4     8    10    12    16    32    64   128   256   (ms per forward, no cache)
          mlx-lm   9.4  13.2  21.4  37.3  45.0  52.8  68.5   131   256   506  1007
          dense   21.5  21.4  21.6  22.4  23.1  23.6  37.5  43.1  50.6  90.0   167
          unpack  42.6  42.6  43.8  45.0  46.0  46.4  57.9  63.2  71.0   110   188
        mlx-lm's kernel costs ~5.5 + 3.9 ms per row; unpack passes it between 10 and 12 rows (stored dense
        weights already at 4).  hybrid12 prefill: 336 / 646 / 1312 / 2790 ms at 512 / 1024 / 2048 / 4096
        tokens = 5.98x / 6.24x / 6.18x / 5.88x over mlx-lm (0.94-0.99 of stored dense).  Decode after a
        512-token context (KV cache, 32 steps): mlx-lm 9.98 ms per token (100.2 tokens/s), hybrid12 10.00
        (100.0), dense 22.0 (45.5), unpack 43.7 (22.9), dense-i8 47.1.  So the hybrid keeps mlx-lm's decode
        speed and its 0.49 GB of stored weights and gives ~6x at prefill; peak working memory rises by
        0.1-0.4 GB (unpacked weights of the layers in flight).  Stored dense weights lose 2.2x at decode
        (8x the bytes per token).

2026-12-08: ENERGY METER, AND WHERE INFERENCE TIME AND ENERGY GO (Greg: speed up and reduce the power consumption of
inference; start with a meter and a per-operation profile).  First entry written in ai_accel; hashes from here on
are ai_accel commits.
- THE METER (energy/, its README has the check).  ioenergy.c reads, without root, (1) the component energy
  estimates of IOReport's "Energy Model" group (what powermetrics prints: CPU, GPU, and DRAM + AMCC + DCS for the
  memory, its controller and its interface), usable on runs of seconds, and (2) the power-management controller's
  measured DC power into the machine, published once a minute.  Check (energy/check_meter.sh,
  energy/results/meter_check_2026-12-08.txt): idle 4.57 W measured against 0.99 W estimated; MLX's BF16 GEMM
  64.5-65.2 against 36.6-37.0; 10 CPU busy loops 21.35 against 10.6; system = 3.17 W + 1.677 x components,
  residuals under 0.8 W; during the 13 minutes of the profile run below (system - 3.17) / components stayed in
  1.63-1.73.  Known value: Apple lists 5 W idle at the wall for this model; the telemetry gives 4.6 W + 0.5 W of
  supply loss.  So: the JOULES BELOW ARE COMPONENT ESTIMATES; the wall sees about 1.7 times as much plus 3 W.
  (That line holds for the three loads of the check only: over the loads measured later the same day the
  measured power is 1.40 to 2.00 times the estimates.  See MEASURED SYSTEM ENERGY OF THE EARLIER ARMS below.)
  A read costs 3 ms, so energy is read around whole runs, not per operation.
- POWER OF ONE OPERATION (lowp/mlx_opmap.py micro, in results/mlx_opmap_qwen3-8b-base_2026-12-08.txt; M4 Pro
  GPU, MLX 0.32.5, BF16, above idle):
    product 2048x4096x12288      7.51 TFLOP/s   34.0 W (GPU 28.3, memory 5.2)    4.5 pJ per FLOP
    matrix-vector 1x4096x12288   183 GB/s       22.2 W (GPU 7.9, memory 13.4)    0.121 J per GB read
    add of two 8192x12288        214 GB/s       28.5 W (GPU 12.8, memory 14.8)   0.133 J per GB moved
  A second of memory-bound work costs 0.65-0.84 of a second of products.  Break-even between a multiplication
  saved and a byte moved: 35 FLOP per byte in time (7.51 TFLOP/s over 214 GB/s), 29 FLOP per byte in energy:
  a scheme level saves slightly more energy than time.
- PROFILE OF Qwen3-8B (lowp/mlx_opmap.py map, run_mlx_opmap.sh; mlx-lm's own model, prefill in chunks of 2048
  through the KV cache as generate_step does it, WikiText tokens).  Classes are timed by evaluating every linear
  layer and the attention call on its own; that costs 8-11% at prefill, and the instrumented model gives the
  unmodified model's logits bit for bit.
    prefill tokens   ms/token   mJ/token   linear layers   attention call   elementwise, norms, cache
       2048           1.99        69          91.7%            4.6%               3.3%
       8192           2.21        80          81.7%           15.3%               3.1%
      16384           2.58        93          70.7%           26.2%               3.0%
      32768           3.27       119          55.6%           41.4%               3.0%
  Power is 34.6-36.3 W throughout (the product's power).  The MLP's three layers are 77% of the linear time.
  - The attention call is two products at the GEMM's rate: with its steps evaluated one by one at 32768 tokens,
    Q K^T takes 23.8 s and the product with V 23.0 s (7.0 and 7.3 TFLOP/s), and mx.fast's whole call takes 48.3 s
    (MLX's separate mask + softmax would add 24.7 s; mx.fast fuses it).
  - NO SCHEME CAN PAY ON THE ATTENTION PRODUCTS at head dimension 128 (from the constants above, not run): an
    element of the T x S score matrix costs 2 x 128 FLOP; a rank-48 level saves a quarter, 64 FLOP, and its last
    pass alone moves 8 bytes per element (three product elements read, one written), worth 280 FLOP at 35 FLOP
    per byte.  The inner dimension would have to exceed about 560.  The same holds for the product with V (the
    first pass reads the T x S matrix).  So at long prompts 41% of prefill is outside the schemes' reach, and
    the bound on a one-level gain (a quarter of the linear time, passes free) falls from 1.30x at 2048 tokens to
    1.16x at 32768.
  - THE CAUSAL MASK WASTES LITTLE in chunked prefill: the masked scores are the upper triangle of each chunk's
    last 2048 columns, 50% of the attention work at 2048 tokens (2.3% of the time) and 5.9% at 32768 (2.4%);
    3.1% and 2.9% of the time at the two lengths between.  Dropped as a direction.
  - DECODE: 64.7 ms and 1.99 J per token after 512 tokens (68.6 ms, 2.14 J after 8192): 29 times the energy of a
    prefill token.  30.7 W, 58% of it in the memory channels.  The weights read per token (15.1 GB) times the
    matrix-vector's 0.121 J per GB give 1.83 J: DECODE ENERGY IS THE BYTES OF WEIGHTS READ.  (Class shares at
    decode are not reported: the forced evaluations double the step time.)
  - ROWS PER STEP after a 512-token context, all rows' logits: 1 row 64.7 ms, 1988 mJ per row; 4 rows 64.9 ms
    in all, 616 mJ per row; 16 rows 126.8 ms, 267 mJ; 64 rows 160.5 ms, 90 mJ; (2048 rows: 69 mJ).  After 8192
    tokens: 753 / 320 / 113 mJ per row at 4 / 16 / 64.  Every method that turns one-row steps into many-row
    steps (speculative decoding, batched serving, parallel generation as in Next-Concept Modeling) divides the
    energy of a row by up to 22-29; that is a larger factor than any scheme gives.  (Component estimates, not
    re-measured.  The measured power is 1.40 times the estimates on one-row decode and 1.8 times on product
    loads, so the measured factor is expected to be about 1.3 times smaller.)
- ENERGY OF THE EXISTING PREFILL ARMS (mlx_prefill.py ttft now prints a ttftJ line per timed prefill;
  results/mlx_prefill_energy_qwen3-8b-base_2026-12-08.txt, medians of 3 rounds, first token equal in all arms):
    arm             2048 tokens: ms      J      time    energy      8192 tokens: ms      J      time    energy
    C (unmodified)       4113    150.1                                  18014    663.7
    D48+peel             3719    133.9   1.106x   1.121x                15454    551.9   1.166x   1.203x
    C+cpu                3247    126.3   1.267x   1.188x                14094    569.6   1.278x   1.165x
    D48+peel+cpu         4031    121.6   1.020x   1.234x                13884    506.8   1.297x   1.310x
  The rank-48 level saves more energy than time (its passes draw less than the products they replace).  The CPU
  and GPU row split saves less energy than time (the CPU adds 4.4-5.3 W) but still saves 14-16%.  Both
  together are the least energy at both lengths, and at 2048 tokens the least-energy arm is not the fastest one.
  (Component estimates.  The measured system power confirms the first two sentences and not the third: see
  MEASURED SYSTEM ENERGY OF THE EARLIER ARMS below.)
- NEXT-CONCEPT MODELING (arXiv:2610.14162, read through a summary of its tables; not run): 12 blocks of width 768,
  8 to 32 passes that each recompute all positions of a level, no KV cache.  Every pass is a many-row step, so it
  is in the cheap-row regime above, but width 768 is below the size where a rank-48 level pays here.
- THREE-MATRIX CHAINS: the tensor of A B C has a flattening of rank n^4 (computed: 16 at n = 2, 81 at n = 3), so
  a one-shot trilinear scheme needs at least n^4 terms against 2 n^3 multiplications for two classical products;
  the bilinear tensor's flattenings have rank n^2, which is where Strassen-type schemes have room.  Chains have
  to be composed bilinear levels; a composed pass (the next level's left program applied to this level's
  products, without writing A B) is the open search objective.  Not started.
- DECODE ENERGY: FEWER BYTES, MORE ROWS (Greg: measure it; lowp/run_decode_energy.sh; mlx_specdec.py gen now
  prints a genJ line per timed generation and mlx_bitnet_prefill.py decode a decodeJ line).
  Fewer bytes of weights per token (context 512, component joules):
    model, weights                     ms/token   mJ/token   watts   GPU share   weights per second
    Qwen3-8B, BF16                       64.7       1988      30.7     40%          117e9
    Qwen3-8B, 4-bit (mlx-lm)             19.9        662      33.3     50%          381e9
    BitNet 2B, packed ternary (mlx-lm)   9.98        253      25.4     52%          209e9
    BitNet 2B, dense BF16                21.8        621      28.4     40%           95e9
    BitNet 2B, hybrid12                  10.0        249      24.9     53%          208e9
  (results/mlx_opmap_qwen3-8b-base-4bit_2026-12-08.txt, results/mlx_bitnet_decode_energy_2026-12-08.txt.)
  4-bit weights cut the decode energy of the 8B model 3.0x (3.25x in time; about 3.5x fewer bytes): the GPU's
  share rises because the weights are unpacked in every step.  At 8192 tokens of context the 4-bit step costs
  24.6 ms and 850 mJ.  The 4-bit model is a different model; its accuracy cost was not measured here.
  LEAD: mlx-lm's packed ternary kernel handles 209e9 weights a second against 381e9 for its 4-bit kernel, with
  half the bytes per weight, so BitNet's decode is not bound by memory traffic.  Reading its 0.49 GB at the
  matrix-vector's 183 GB/s would take under 3 ms against the 10 ms measured.  A one-row ternary kernel is
  unexamined; the earlier row sweep fits mlx-lm's kernel as about 5.5 ms fixed + 3.9 ms per row.
  (Examined in ONE-ROW TERNARY KERNEL below: the 3 ms bound left out the output head and the cost of a call.)
  The 4-bit prefill is slower than BF16's (2.12 against 1.99 ms per token at 2048, 75 against 69 mJ), and its
  profile is the same (linear layers 92.8% at 2048 tokens, 82.7% at 8192).
  More rows per target pass, speculative decoding with the Qwen3-0.6B 4-bit draft (context 2048, 8 prompts,
  200 tokens, means; results/mlx_specdec_energy_*_2026-12-08.txt):
    target   arm                   ms/token   mJ/token   time gain   energy gain   target passes
    BF16     no draft                65.3       2004
    BF16     k = 4                   25.9        990      2.52x        2.03x           60
    BF16     adaptive, T = 0.5       25.8        912      2.53x        2.20x           62
    4-bit    no draft                20.2        715
    4-bit    k = 1                   15.5        563      1.30x        1.27x          114
    4-bit    k = 4                   14.7        545      1.38x        1.31x           65
    4-bit    adaptive, T = 0.7       12.2        418      1.65x        1.71x           60
  Speculative decoding halves the energy of a BF16 token.  It saves less energy than time on the BF16 target
  (power rises from 30.7 W to 35-38 W: the passes of several rows are product work) and the adaptive stop
  saves 8-23% of the energy of fixed k = 4 at equal or better time (fewer rejected rows).  From BF16 one row at
  a time to 4-bit with the adaptive draft: 65.3 -> 12.2 ms and 2004 -> 418 mJ per token, 5.4x and 4.8x.  As
  measured on 2026-12-07, a speculative output leaves the no-draft output at near-ties (here in 6 to 8 of the
  8 prompts somewhere in 200 tokens).  (The energies of this bullet are component estimates.  Measured: 4-bit
  weights 2.3x, speculative decoding 1.7-1.9x and 1.3-1.6x, both together 3.7x: see MEASURED SYSTEM ENERGY OF
  THE EARLIER ARMS below.)
- ONE-ROW TERNARY KERNEL (Greg: do it; lowp/mlx_ternrow.py, run_mlx_ternrow.sh,
  results/mlx_ternrow_2026-12-08.txt; BitNet b1.58 2B, context 512, random token ids).
  Where mlx-lm's step goes (command split: the ternary layers replaced by a copy of their input, the head left
  out, both), of 10.07 ms per token:
    the 210 ternary matrices                       5.39 ms
    the output head                                2.71 ms   (the tied embeddings, 128256 x 2560 in BF16: 0.66 GB
                                                              read per token, at 242 GB/s)
    the rest (norms, attention, cache, residuals)  1.94 ms
  So the bound in the lead above was wrong: the head alone reads more bytes per token than all the ternary
  matrices (0.66 against 0.52 GB), and a kernel call costs time that does not depend on the matrix.
  One call of a kernel (30 layers' weights in one graph; a call that reads one packed row: 7.4 us):
    matrix                 mlx-lm     sgn4     gain    sgn4, packed bytes
    q, o     2560 x 2560   21.0 us   15.5 us   1.35x    106 GB/s
    k, v      640 x 2560   11.3 us   10.3 us   1.10x     40 GB/s
    gate, up 6912 x 2560   40.6 us   26.9 us   1.51x    164 GB/s
    down     2560 x 6912   40.6 us   26.9 us   1.51x    164 GB/s
  sgn4 is mlx-lm's kernel source with one change: the term x (field - 1), which mlx-lm computes as an integer
  subtraction, a conversion to FP32 and a multiply-add, becomes select(0, select(-x, x, field == 2),
  field != 1).  The terms and their order are the same, so the output is mlx-lm's bit for bit (and both are the
  correctly rounded BF16 value of the exact product in all 21 matrices of layers 0, 14, 29).  Beyond its 7.4 us
  a call reads the packed weights at about 230 GB/s ((26.9 - 7.4) us for 4.42 MB), near the 242 GB/s of the
  head's matrix-vector product: the kernel is at the memory rate, and what is left is the cost of a call.
  What did not help: lookup tables per group of 2 or 4 columns (0.26-0.76x: an output is K/4 table reads from
  0.7-1.8 MB, slower on this GPU than K select-adds); mlx-lm's multiply on the same layout from the generator
  (mad4, 1.00x: a control); one column per thread and step (sgn1, 1.05-1.29x: less than sgn4); the sum as two masked
  sums minus the sum of x (sel4: sgn4's time, but 3 outputs of 21 matrices one unit of the last place off).
  The step (129 steps, 5 rounds, least; logits of the timed steps against mlx-lm's):
    arm        ms/token   gain     logits
    mlx-lm      10.11              
    sgn4         8.45     1.197x   equal
    sgn4+f       8.45     1.197x   equal   (q, k, v in one call; gate, up in one)
    sgn4+ff      8.26     1.223x   equal   (also relu2(gate) * up inside the gate, up call)
  Fusing calls gains little: three calls in one graph already overlap (q, k, v: 23.9 us as three calls, 23.7 as
  one).  Of the 8.26 ms, the head is 2.7, the rest 1.9, the ternary matrices about 3.6 (0.52 GB at 230 GB/s is
  2.3 ms).  Python time per call counts in full: a wrapper that rebuilt the kernel's source text in every call
  (3 us) cost 0.6 ms a token until it was removed.
  The same change in mlx-lm's own kernel, which serves any number of rows (command patch: a forward of T
  tokens, logits of all positions, bits against the original):
    tokens     1       4       64      512     2048
    gain     1.21x   1.44x   1.69x   1.70x   1.69x     logits equal at every T
  That is a four-line change to mlx_lm/models/bitlinear_layers.py with no change of output.  At 512 tokens and
  more the unpack-then-GEMM path of 2026-12-08 (arm hybrid12, 5.9-6.2x) is still 3.5x faster than the changed
  kernel.  Nothing is filed upstream; filing is Greg's call.
  ENERGY, MEASURED (command power: three published minutes of generation steps per arm, context 512-576):
    arm        tokens/s   system W   system mJ/token   component W   component mJ/token
    mlx-lm      100.0      38.1         381 (375-390)     25.0            250
    sgn4+ff     122.1      43.1         353 (344-358)     28.3            231
  The faster kernel draws 5 W more: the measured energy per token is 1.08x less, the time 1.22x less.
  CAUTION ON THE COMPONENT ESTIMATES (results/mlx_ternrow_estimate_gap_2026-12-08.txt): an earlier form of the
  same kernel (float4 sums, a 4-byte load through a cast pointer; 9.03 ms per token) read 5.2 W of GPU power
  against mlx-lm's 13.8 W and so 1.46-1.60x less component energy per token, while the measured system power
  was 38.0 against 38.8 W and the measured gain 1.13x.  The estimate moved by 8.6 W where the measured power moved by 0.8 W, and the
  line of the meter check (system = 3.17 W + 1.677 x components) gives 45.1 W for mlx-lm's arm, where 38.1 W
  is measured.  So component joules can rank two kernels wrongly; an energy gain is a claim only when the
  measured system power over minutes shows it.  The energy gains above in this entry (the prefill arms, 4-bit
  weights, speculative decoding) were component estimates; the next bullet has their check.
- MEASURED SYSTEM ENERGY OF THE EARLIER ARMS (Greg: re-measure; lowp/run_power.sh, command power of
  mlx_prefill.py and mlx_specdec.py, minutes() in energy/ioenergy.py; results/mlx_power_*_2026-12-08.txt).
  Every arm runs back to back for three published minutes of the measured DC input power; the watts of the
  three minutes of an arm differ by at most 2.4 W (the 4-bit no-draft arm) and by under 1.6 W in every other
  arm.  System mJ per token = measured watts x seconds per token; gains are against the first arm of each
  group; "estimate" is the gain the component joules gave earlier today.
  Prefill, Qwen3-8B BF16 (arms as in ENERGY OF THE EXISTING PREFILL ARMS):
    tokens  arm            ms/token   system W   system mJ/token   time gain   energy gain   estimate
    2048    C               2.013      64.3         129.4
    2048    D48+peel        1.823      61.4         112.0           1.104x       1.155x       1.121x
    2048    C+cpu           1.622      70.6         114.5           1.241x       1.130x       1.188x
    2048    D48+peel+cpu    1.986      59.1         117.4           1.014x       1.102x       1.234x
    8192    C               2.203      65.9         145.1
    8192    D48+peel        1.889      62.9         118.8           1.166x       1.221x       1.203x
    8192    C+cpu           1.775      69.9         124.1           1.241x       1.169x       1.165x
    8192    D48+peel+cpu    1.742      69.0         120.2           1.265x       1.207x       1.310x
  Confirmed: the rank-48 level saves more energy than time (it draws 3 W less than the unmodified model), and
  the CPU and GPU row split saves less energy than time (it draws 4.0-6.3 W more).  Not confirmed: "both
  together are the least energy".  Measured, the level alone on the GPU is the least energy at both lengths
  (112.0 and 118.8 mJ per token); the three changed arms are within 5% of each other (one run of each).
  Decode, context 2048, 8 prompts, 200 tokens, draft Qwen3-0.6B 4-bit (the 4-bit target was run twice, the
  second time in the order no draft, k = 4, k = 1, adaptive; both runs are given):
    target   arm                 ms/token       system W      system mJ/token   time gain     energy gain   estimate
    BF16     no draft            64.25          42.2          2714
    BF16     k = 4               25.62          62.2          1594              2.51x         1.70x         2.03x
    BF16     adaptive, T = 0.5   25.51          54.8          1398              2.52x         1.94x         2.20x
    4-bit    no draft            20.60, 20.66   56.9, 57.9    1173, 1196
    4-bit    k = 1               15.23, 15.49   70.3, 69.1    1071, 1069        1.35, 1.33x   1.10, 1.12x   1.27x
    4-bit    k = 4               14.61, 14.64   61.2, 62.3     894,  913        1.41, 1.41x   1.31, 1.31x   1.31x
    4-bit    adaptive, T = 0.7   12.15, 12.31   60.3, 62.4     733,  768        1.70, 1.68x   1.60, 1.56x   1.71x
  4-bit weights against BF16, no draft: 3.1x in time, 2.3x in measured energy (estimate 2.8x at this context).
  BF16 one row at a time to 4-bit with the adaptive draft: 5.2-5.3x in time, 3.5-3.7x in measured energy
  (estimate 4.8x).  Every gain is there in the measured power.  The gains that move work from reading weights
  to products of several rows are smaller than estimated, because one-row BF16 decode draws only 42 W at the
  system where the many-row arms draw 55-62 W; the adaptive stop still saves 12-18% of the energy of fixed
  k = 4.  The k = 1 arm draws 7-9 W more than k = 4 at equal component watts (37.2 and 36.9; 36.8 and 37.3),
  in both orders; the cause was not looked for.
  WHY THE ESTIMATES MISS: the measured power is 1.40 times the component estimates on one-row BF16 decode,
  1.52 on BitNet decode, 1.53-1.57 on BF16 speculative decoding, 1.65-1.89 on 4-bit decode, 1.73-1.80 on GPU
  prefill and 1.90-2.00 on the prefill arms with a CPU part; the line of the meter check (3.17 W + 1.677 x components) is off by -11.7 to +6.9 W.  A least-
  squares fit (energy/fit_power.py, energy/results/fit_power_2026-12-08.txt) over the 19 arm readings above,
  the 6 minutes of the BitNet arms and the idle minute gives system = 3.1 x CPU + 2.0 x GPU + 1.2 x (DRAM +
  AMCC + DCS) - 1.7 W, residuals -3.7 to +8.1 W (the largest is the k = 1 arm).  This is a description of one
  evening's loads, not a calibration: a component watt of memory traffic shows as about one watt at the
  system, a GPU watt as two, a CPU watt as three.  So component joules overstate the gain of any method
  that trades memory traffic for GPU or CPU work, and understate the gain of the reverse.
- Open: the head of BitNet's step (0.66 GB of BF16 read per token: a
  smaller head, or logits of fewer tokens); the calls of the step that are not products (1.9 ms); the change
  to mlx-lm's kernel upstream (Greg's call); a profile of a model whose every step has many rows (a diffusion
  or Next-Concept model); the accuracy cost of 4-bit weights beside its energy gain; the composed-pass search.
