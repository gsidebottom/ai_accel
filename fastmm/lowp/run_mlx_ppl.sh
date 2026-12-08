#!/bin/bash
# WikiText-2 scores of scheme plans inside Qwen3's linear layers on the GPU (lowp/mlx_ppl.py)
# usage: run_mlx_ppl.sh MODEL_NAME ARMS CHUNKS REFS
cd "$(dirname "$0")/.." || exit 1
m=$1; out=results/mlx_ppl_$(echo $m | tr 'A-Z' 'a-z')_$(date +%F).txt
{
  echo "# mlx_ppl $m $(git rev-parse --short HEAD) $(date)"
  ~/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_ppl.py ppl ~/models/$m \
    ~/models/data/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet \
    --arms "$2" --chunks "$3" --len 2048 --ref "$4"
} > "$out" 2>&1
