#!/bin/bash
# 16-bit (BF16, FP16) rounding error of the 2x2 and 4x4 levels over an FP32-accumulating GEMM,
# emulated on the CPU (rust/src/bin/lowperr.rs); the gate against DropSW's measured errors
# (arXiv:2612.03052, 4096^2 N(0,1)) is the first block of the log.
cd "$(dirname "$0")/.." || exit 1
(cd rust && cargo build --release --bin lowperr) || exit 1
out=results/lowperr_$(date +%F).txt
{
  echo "# lowperr $(git rev-parse --short HEAD) $(date)"
  rust/target/release/lowperr --root . \
    --shapes 4096x4096x4096,8192x8192x8192,4096x4096x14336,4096x14336x4096 \
    --dists gauss,bos --seeds 1,2,3 --precs bf16,fp16 --modes fused,unfused \
    --plans C,W,W/W,W/W/W,S,S/S,SWd,SWd/SWd,SWd/SWd/SWd,SW,SW/SW,D48,D48r,D48/W,D48/SWd
  echo "# LOWPERR_DONE $(date)"
} > "$out" 2>&1
