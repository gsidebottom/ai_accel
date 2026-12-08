#!/bin/bash
# Whole-model prefill and decode of BitNet b1.58 2B with the ternary layers' products replaced (lowp/mlx_bitnet_prefill.py).
# usage: run_mlx_bitnet_prefill.sh [SECTION all|arms|unpack] [MODEL DIR, default ~/models/bitnet-b1.58-2B-4T] [DIR of unpacked layers, default ~/models/bitnet-i8]
#   arms    check and prefill time of dense, dense-i8 and the act8 arms (exact schemes)
#   unpack  per-call unpacking of the packed weights and the hybrid with mlx-lm's kernel: check, rows 1-256, prefill, decode
cd "$(dirname "$0")/.." || exit 1
SEC=${1:-all}; M=${2:-$HOME/models/bitnet-b1.58-2B-4T}; B=${3:-$HOME/models/bitnet-i8}; d=$(date +%F)
py() { perl -e 'alarm shift; exec @ARGV' "$1" ~/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_bitnet_prefill.py "${@:2}" --model "$M"; }
hdr() { echo "# mlx_bitnet_prefill $1 $(git rev-parse --short HEAD) (uncommitted) $(date)"; }
if [ "$SEC" = all ] || [ "$SEC" = arms ]; then
  { hdr check
    py 900 check --tokens 512,2048 --i8 "$B/L14_q_proj_2560x2560.i8"
  } > results/mlx_bitnet_prefill_check_$d.txt 2>&1
  { hdr bench
    py 2400 bench --tokens 512,1024,2048,4096 --rounds 5
  } > results/mlx_bitnet_prefill_bench_$d.txt 2>&1
  echo "# RUN_MLX_BITNET_PREFILL_ARMS_DONE" >> results/mlx_bitnet_prefill_bench_$d.txt
fi
if [ "$SEC" = all ] || [ "$SEC" = unpack ]; then
  H=hybrid12
  { hdr "unpack per call, and the hybrid with mlx-lm's kernel below 12 rows"
    py 600 check --tokens 512 --arms mlx-lm,dense,unpack,$H
    py 900 bench --tokens 1,2,4,8,10,12,14,16,32,64,128,256 --arms mlx-lm,dense,dense-i8,unpack,$H --rounds 5
    py 1800 bench --tokens 512,1024,2048,4096 --arms mlx-lm,dense,unpack,$H --rounds 5
    py 900 decode --context 512 --arms mlx-lm,dense,dense-i8,unpack,$H --rounds 5
  } > results/mlx_bitnet_prefill_unpack_$d.txt 2>&1
  echo "# RUN_MLX_BITNET_PREFILL_UNPACK_DONE" >> results/mlx_bitnet_prefill_unpack_$d.txt
fi
