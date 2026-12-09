#!/bin/bash
# Measured system power of the arms whose energy gains were first reported from component estimates
# (2026-12-08): speculative decoding and 4-bit weights on Qwen3-8B, and the prefill arms.  Every arm runs for
# MINUTES published minutes of the machine's DC input power (energy/README.md).  Needs `make -C energy`.
# About 75 minutes at 3 minutes per arm.  Logs: results/mlx_power_*_DATE.txt.
#   run_power.sh [MINUTES]
cd "$(dirname "$0")/.." || exit 1
d=$(date +%F)
n=${1:-3}
PY="$HOME/.venvs/mlx-lowp/bin/python -I -u"
data=~/models/data/wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet
hdr() { echo "# $1 $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (uncommitted)') $(date)"; }
{ hdr "measured power, speculative decoding, target Qwen3-8B-Base-4bit, draft Qwen3-0.6B-Base-4bit"
  $PY lowp/mlx_specdec.py power ~/models/Qwen3-8B-Base-4bit ~/models/Qwen3-0.6B-Base-4bit $data --ks 1,4 --taus 0.7 --minutes $n --timeout 2400
} 2>&1 | sed "s|$HOME|~|g" > results/mlx_power_specdec_qwen3-8b-base-4bit_$d.txt
{ hdr "measured power, speculative decoding, target Qwen3-8B-Base, draft Qwen3-0.6B-Base-4bit"
  $PY lowp/mlx_specdec.py power ~/models/Qwen3-8B-Base ~/models/Qwen3-0.6B-Base-4bit $data --ks 4 --taus 0.5 --minutes $n --timeout 2400
} 2>&1 | sed "s|$HOME|~|g" > results/mlx_power_specdec_qwen3-8b-base_$d.txt
{ hdr "measured power, prefill arms, Qwen3-8B-Base"
  perl -e 'alarm shift; exec @ARGV' 4200 $PY lowp/mlx_prefill.py power ~/models/Qwen3-8B-Base $data \
      --arms C,D48+peel,C+cpu,D48+peel+cpu --lens 2048,8192 --minutes $n
} 2>&1 | sed "s|$HOME|~|g" > results/mlx_power_prefill_qwen3-8b-base_$d.txt
echo "# RUN_POWER_DONE $(date)" >> results/mlx_power_prefill_qwen3-8b-base_$d.txt
