#!/bin/bash
# Fused-pass plans against MLX's GEMM on the GPU in 16 bits (lowp/mlx_fused.py): gate, then timings
# usage: run_mlx_fused.sh [DTYPE]
cd "$(dirname "$0")/.." || exit 1
dt=${1:-bf16}; out=results/mlx_fused_${dt}_$(date +%F).txt
{
  echo "# mlx_fused $(git rev-parse --short HEAD) $(date)"
  ~/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_fused.py gate
  ~/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_fused.py bench --dtype "$dt" --reps 20 --rounds 5 \
    --shapes 2048x2048x2048,4096x4096x4096,4096x4096x14336,4096x14336x4096,8192x8192x8192 \
    --plans C,B2,B4,W,SWd,W/W,SWd/SWd,SW/SW,D48,D48/SWd,SWd/D48,ops:W,ops:W/W,opc:W,opc:W/W
} > "$out" 2>&1
