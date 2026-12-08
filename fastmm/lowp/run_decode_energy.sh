#!/bin/bash
# Energy of decode (2026-12-08): fewer bytes of weights per token (4-bit Qwen3-8B, BitNet's packed ternary) and
# more rows per target pass (speculative decoding with a Qwen3-0.6B 4-bit draft).  Needs `make -C energy`.
# About 20 minutes.  Logs: results/mlx_opmap_qwen3-8b-base-4bit_DATE.txt, results/mlx_specdec_energy_*_DATE.txt,
# results/mlx_bitnet_decode_energy_DATE.txt.
cd "$(dirname "$0")/.." || exit 1
d=$(date +%F)
PY="$HOME/.venvs/mlx-lowp/bin/python -I -u"
data=~/models/data/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet
hdr() { echo "# $1 $(git rev-parse --short HEAD) (uncommitted) $(date)"; }
lowp/run_mlx_opmap.sh Qwen3-8B-Base-4bit 2048,8192 512,8192 4,16,64 2
{ hdr "specdec energy, target Qwen3-8B-Base, draft Qwen3-0.6B-Base-4bit"
  $PY lowp/mlx_specdec.py gen ~/models/Qwen3-8B-Base ~/models/Qwen3-0.6B-Base-4bit $data --ks 4 --taus 0.5 --timeout 1500
} > results/mlx_specdec_energy_qwen3-8b-base_$d.txt 2>&1
{ hdr "specdec energy, target Qwen3-8B-Base-4bit, draft Qwen3-0.6B-Base-4bit"
  $PY lowp/mlx_specdec.py gen ~/models/Qwen3-8B-Base-4bit ~/models/Qwen3-0.6B-Base-4bit $data --ks 1,4 --taus 0.7 --timeout 1500
} > results/mlx_specdec_energy_qwen3-8b-base-4bit_$d.txt 2>&1
{ hdr "BitNet b1.58 2B decode energy"
  perl -e 'alarm shift; exec @ARGV' 900 $PY lowp/mlx_bitnet_prefill.py decode --context 512 --steps 129 \
      --arms mlx-lm,dense,hybrid12 --rounds 5 --model ~/models/bitnet-b1.58-2B-4T
} > results/mlx_bitnet_decode_energy_$d.txt 2>&1
echo "# RUN_DECODE_ENERGY_DONE" >> results/mlx_bitnet_decode_energy_$d.txt
