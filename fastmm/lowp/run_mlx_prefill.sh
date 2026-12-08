#!/bin/bash
# Prefill time (time to first token) and WikiText-2 scores of Qwen3 in mlx-lm with the fused Metal
# scheme levels in its linear layers (lowp/mlx_prefill.py)
# usage: run_mlx_prefill.sh MODEL_NAME [ARMS] [LENS] [ROUNDS] [CHUNKS]
cd "$(dirname "$0")/.." || exit 1
m=$1
arms=${2:-C,W+peel,W/W+peel,SWd/SWd+peel,D48+peel,D48/SWd+peel}
lens=${3:-2048,4096,8192,16384}
py="$HOME/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_prefill.py"
data=~/models/data/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet
tag=$(echo $m | tr 'A-Z' 'a-z')_$(date +%F)
{
  echo "# mlx_prefill $m $(git rev-parse --short HEAD) $(date)"
  $py gate
  $py ttft ~/models/$m $data --arms "$arms" --lens "$lens" --rounds ${4:-3}
} > results/mlx_prefill_$tag.txt 2>&1
$py ppl ~/models/$m $data --arms "$arms" --chunks ${5:-32} --len 2048 > results/mlx_prefill_ppl_$tag.txt 2>&1
