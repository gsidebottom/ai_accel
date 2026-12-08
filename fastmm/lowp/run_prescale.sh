#!/bin/bash
# exact power-of-two prescaling against the <bos> row and outlier channels (lowperr --prescales)
cd "$(dirname "$0")/.." || exit 1
(cd rust && cargo build --release --bin lowperr) || exit 1
out=results/lowperr_prescale_$(date +%F).txt
{
  echo "# lowperr prescale $(git rev-parse --short HEAD) $(date)"
  rust/target/release/lowperr --root . --shapes 4096x4096x4096,4096x4096x14336 \
    --dists gauss,bos,chan,boschan --seeds 1,2 --precs bf16,fp16 --modes fused \
    --plans C,W,W/W,SWd,SWd/SWd,D48,D48/SWd --prescales none,row,rowo,col,rowcol
  echo "# LOWPERR_DONE $(date)"
} > "$out" 2>&1
