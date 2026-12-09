#!/bin/bash
# One-row ternary kernels on BitNet b1.58 2B: check against the exact product, time per call, where the
# generation step goes, the step per arm, minutes of measured power, and the
# same change in mlx-lm's own kernel.  About 14 minutes.
#   run_mlx_ternrow.sh [MINUTES_PER_ARM]
set -u
cd "$(dirname "$0")"
PY="$HOME/.venvs/mlx-lowp/bin/python -I -u"
out=../results/mlx_ternrow_$(date +%F).txt
{
  echo "# one-row ternary kernels $(git rev-parse --short HEAD)$(git diff --quiet || echo ' (uncommitted)') $(date)"
  $PY mlx_ternrow.py check
  $PY mlx_ternrow.py bench
  $PY mlx_ternrow.py split
  $PY mlx_ternrow.py decode
  $PY mlx_ternrow.py power --arms mlx-lm,sgn4+ff --minutes "${1:-3}"
  $PY mlx_ternrow.py patch --rounds 3
  echo "# RUN_MLX_TERNROW_DONE"
} 2>&1 | sed "s|$HOME|~|g" > "$out"
