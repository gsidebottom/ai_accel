#!/bin/bash
# Time and energy of Qwen3 inference on MLX by operation class (lowp/mlx_opmap.py); needs `make -C energy`.
# usage: run_mlx_opmap.sh MODEL_NAME [PREFILL_LENS] [DECODE_CONTEXTS] [ROWS] [ROUNDS]
cd "$(dirname "$0")/.." || exit 1
m=$1
py="$HOME/.venvs/mlx-lowp/bin/python -I -u lowp/mlx_opmap.py"
data=~/models/data/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet
tag=$(echo $m | tr 'A-Z' 'a-z')_$(date +%F)
{
  echo "# mlx_opmap $m $(git rev-parse --short HEAD) $(date)"
  $py micro
  $py map ~/models/$m $data --prefill "${2:-2048,8192,16384}" --decode-ctx "${3:-512,8192}" --rows "${4:-4,16,64}" \
      --rounds ${5:-2}
} > results/mlx_opmap_$tag.txt 2>&1
