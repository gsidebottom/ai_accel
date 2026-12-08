#!/bin/bash
# Exact integer scheme products for ternary prefill (lowp/mlx_exact.py): bounds, exactness, timings.
# usage: run_mlx_exact.sh [DIR of unpacked BitNet layers, default ~/models/bitnet-i8 (ternary/bitnet_unpack.py)]
cd "$(dirname "$0")/.." || exit 1
B=${1:-$HOME/models/bitnet-i8}; d=$(date +%F)
py() { perl -e 'alarm shift; exec @ARGV' "$1" ~/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_exact.py "${@:2}"; }
hdr() { echo "# mlx_exact $1 $(git rev-parse --short HEAD) (uncommitted) $(date)"; }
L14=$B/L14_gate_proj_6912x2560.i8,$B/L14_down_proj_2560x6912.i8,$B/L14_q_proj_2560x2560.i8
{ hdr bounds
  py 300 bounds --plans S,W,SWd,S/S,W/W,S/S/S,D48,D48r,D48/S,R336,R363,R633,PM2x4x4,PM4x4x2,PM4x2x4,PM4x4x8,PM8x4x4,PM4x8x4,PM8x4x8,PM4x8x8,PM8x8x4,PM8x8x8,B2,B4
} > results/mlx_exact_bounds_$d.txt 2>&1
{ hdr check
  py 1200 check --plans 'C:f32,C:h,C:bf16,S:h,S/S:h,S/S/S:h,D48:h,D48:f32,D48:h>bf16,D48r:h,D48r:f32,W/W:h,W/W:f32,D48/S:h' --files "$L14"
  for l in 0 29; do
    py 600 check --acts gauss,uniform,worst --plans 'S/S:h,D48:h,D48:h>bf16' \
      --files "$B/L${l}_gate_proj_6912x2560.i8,$B/L${l}_down_proj_2560x6912.i8,$B/L${l}_q_proj_2560x2560.i8"
  done
} > results/mlx_exact_check_$d.txt 2>&1
{ hdr "bench, BitNet b1.58 2B shapes (layer 14)"
  for M in 2048 4096; do
    py 1500 bench --rows $M --plans 'C:bf16,U:bf16,C:fp16,C:f32,C:h,S:h,S/S:h,S/S/S:h,D48:h,D48:f32,S/S:h>bf16,D48:h>bf16,bitlinear:f32' --files "$L14"
  done
} > results/mlx_exact_bench_bitnet_$d.txt 2>&1
{ hdr "bench, larger shapes with random ternary weights"
  for M in 2048 8192; do
    py 1500 bench --rows $M --plans 'C:bf16,U:bf16,C:h,S/S:h,D48:h,S/S:h>bf16,D48:h>bf16,S/S/S:h>bf16' --files rand:12288x4096,rand:4096x12288,rand:8192x8192
  done
} > results/mlx_exact_bench_large_$d.txt 2>&1
echo "# RUN_MLX_EXACT_DONE" >> results/mlx_exact_bench_large_$d.txt
