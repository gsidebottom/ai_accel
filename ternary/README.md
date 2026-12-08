# Ternary weight matrices: how few additions?

Question (Greg, 2026-12-07): can faster schemes be found for the operations of 1.58-bit ternary models
(BitNet b1.58)?  Every Linear layer of such a model computes y = W x with W in {-1, 0, +1}^(N x K) and x an
integer vector (8-bit activations).  There are no multiplications to save, so the cost is the number of
additions, and the tools are those of straight-line programs, not bilinear schemes.

- `fastmm/rust/src/bin/ternadd.rs` (crate `fmm`): counts additions for the direct sum, for tables over groups of g columns
  (each distinct row pattern of a group formed once, from its two halves), and for a greedy shared-pair search
  (Paar) inside groups of G columns; the greedy programs are run on random integers against the direct sums.
- `bitnet_unpack.py`: unpacks weights of microsoft/bitnet-b1.58-2B-4T (MIT; `~/models/bitnet-b1.58-2B-4T`,
  1.18 GB, downloaded 2026-12-07 with Greg's permission) to raw int8 (`~/models/bitnet-i8`, layers 0, 14, 29).
  Read downloaded data with `python -I`.
- `run_counts.sh` -> `results/ternadd_counts_2026-12-07.txt`; `results/bitnet_unpack_2026-12-07.txt` (densities).

## Result (2026-12-07)

The model: 30 layers, hidden 2560, MLP 6912; per layer gate/up 6912x2560, down 2560x6912, q/o 2560x2560,
k/v 640x2560; 38-55% zeros, +1 and -1 balanced.

| matrix | direct | best table | greedy pairs, G = 64 / 128 / 256 |
|---|---|---|---|
| random 6912x2560, 40% zeros | 10.61 M | 2.91 M at g = 7 (3.64x) | 3.36x / 3.47x / 3.57x (4 of 10 groups) |
| layer 14 gate 6912x2560 | 10.34 M | 2.90 M at g = 7 (3.57x) | 3.32x / 3.43x / 3.55x (4 of 10 groups) |
| the same, entries shuffled | 10.34 M | 2.91 M at g = 7 (3.56x) | 3.30x / - / - |
| layer 0 / 29 gate | 10.76 / 10.38 M | 3.85x / 3.67x at g = 7 | 3.56x / 3.38x at G = 64 |
| random 2560x6912, 40% zeros | 10.61 M | 3.34 M at g = 12 (3.18x) | 3.03x at G = 64 |
| layer 14 down 2560x6912 | 10.56 M | 3.32 M at g = 12 (3.18x) | 3.04x at G = 64 |
| random 2560x2560, 51% zeros | 3.21 M | 1.21 M at g = 12 (2.66x) | 2.70x at G = 64 |
| layer 14 q 2560x2560 | 3.21 M | 1.16 M at g = 12 (2.78x) | 2.77x at G = 64 |

- Tables cut the additions 2.7-3.9x, the known log factor.  Table g = 8 and the greedy search at G = 8 agree
  to 0.006% (3,083,243 against 3,083,416), two independent counts.
- TRAINED WEIGHTS HAVE NO EXTRA STRUCTURE TO SHARE: the real MLP matrix needs 0.3% fewer additions than its own
  shuffled copy; a column permutation changes nothing; attention's q is 4% better than random, layer 0's gate
  about 5%.
- The greedy search does not beat tables at G <= 256 (it gains slowly with G; G = K is out of reach in memory).
- Counting bound (estimate): a matrix of this size and density holds about 2.8e7 bits, an addition names two of
  ~3e6 signals (24-44 bits), so at least 0.6-1.2 M additions; at most ~2.5-4.5x is left below the tables.
- NOT MEASURED: time.  The direct sum is plain SIMD; a table of 3^7 patterns needs one indexed load per output
  and group.  bitnet.cpp's kernels use in-register tables of 2-3 weights for that reason.  A count 3.6x lower
  is not a time 3.6x lower.

## Prefill: exact integer schemes (2026-12-07)

At prefill a BitLinear call is a matrix times a matrix, so bilinear schemes apply after all, and on integers
they are exact.  `fastmm/lowp/mlx_exact.py`, `fastmm/results/mlx_exact_*_2026-12-07.txt`: the
rank-48 4x4 scheme gives the product bit for bit, 1.04-1.13x faster than MLX's dense BF16 GEMM on this model's
shapes (2048-4096 tokens), up to 1.22x on larger ternary shapes.  A dense GEMM on the unpacked weights is 6.8x
faster at prefill than mlx-lm's packed BitLinear kernel.  Notes in doc/fastmm_plan.md.

## Prefill of the whole model (2026-12-08)

`fastmm/lowp/mlx_bitnet_prefill.py` (`run_mlx_bitnet_prefill.sh`,
`fastmm/results/mlx_bitnet_prefill_*_2026-12-08.txt`) swaps the model's 210 ternary layers in mlx-lm and
times one prefill (30 layers on random token ids, logits of the last token):

| tokens | mlx-lm kernel | dense BF16 | dense, int8 weights | 8-bit activations, dense | + rank-48 scheme | + kept right factors |
|---|---|---|---|---|---|---|
| 512 | 2011 ms | 314 | 343 | 339 | 387 | 328 |
| 2048 | 8105 ms | 1289 | 1331 | 1394 | 1364 | 1292 |
| 4096 | 16425 ms | 2773 | 2843 | 3002 | 2836 | 2756 |

Dense products are 5.9-6.5x faster than mlx-lm's kernel (253 to 1589 tokens/s at 2048 tokens), with outputs
equal to rounding level.  The exact scheme gives logits bit for bit equal to the dense product on 8-bit
activations and is 1.02-1.06x faster at 2048-4096 tokens (1.08-1.09x with the right factors kept, 13 GB); it
loses at 512-1024 tokens unless the factors are kept.

No extra stored memory is needed for the 6x (`results/mlx_bitnet_prefill_unpack_2026-12-08.txt`): arm `unpack`
writes a layer's weights in BF16 from the packed ones in one Metal pass per call (21 ms per forward in all, output
bit for bit that of the dense arm), and arm `hybrid12` uses mlx-lm's kernel below 12 rows:

| | mlx-lm | hybrid12 | dense (stored BF16) |
|---|---|---|---|
| prefill, 512 tokens | 2011 ms | 336 (5.98x) | 315 |
| prefill, 2048 tokens | 8109 ms | 1312 (6.18x) | 1289 |
| prefill, 4096 tokens | 16410 ms | 2790 (5.88x) | 2770 |
| decode, ms per token | 9.98 | 10.00 | 22.0 |
| stored ternary weights | 0.49 GB | 0.49 GB | 3.88 GB |

mlx-lm's kernel is the right tool for decode (one row); its cost grows by 3.9 ms per row and unpacking passes it
at 10-12 rows.  The gap was not found reported upstream (mlx-lm PR 219, issue 1966); notes in doc/fastmm_plan.md.
