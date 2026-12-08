#!/bin/bash
# The classical split's speed in the Rust port (rust/, fmmbench) against the C library (test_fmm)
# at sizes beyond the calibration, where the public call takes it: both against Accelerate's GEMM,
# both reading the calibration in results/, alternating runs, two rounds.  Each program also runs
# its fixed cases (4096 in larger storage, 8192 with a budget, four rectangular shapes).
# About 20 minutes, the machine otherwise idle; about 25 GB at 20000 in f64.
#   ./run_rust_vs_c_split.sh > results/rust_vs_c_split_$(date +%F).txt
cd "$(dirname "$0")" || exit 1
export FMM_CALIB_DIR=results
make build/libfmm.a build/test_fmm > /dev/null || exit 1
(cd rust && cargo build --release --bin fmmbench 2> /dev/null) || exit 1
echo "# Rust vs C library, the classical split; $(date '+%Y-%m-%d %H:%M'); $(sysctl -n machdep.cpu.brand_string); ai_accel $(git -C .. rev-parse --short HEAD) + working tree"
for round in 1 2; do
  echo "## C round $round  $(date '+%H:%M')"; ./build/test_fmm 16000 20000
  echo "## Rust round $round  $(date '+%H:%M')"; ./rust/target/release/fmmbench 16000 20000
done
echo "# done $(date '+%H:%M')"
