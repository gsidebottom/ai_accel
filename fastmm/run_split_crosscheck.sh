#!/bin/bash
# The classical split (C2/) in the Rust library against the C library's: plans, predicted times and
# results must be identical, bit for bit (rust/src/bin/crosscheck.rs).  The split is taken beyond the
# calibrated range and where a plan's workspace does not fit in memory, so both are provoked at
# sizes that take seconds:
#   - a copy of the calibration cut off at 1024 (build/calib_cut: every entry with a dimension above
#     1024 removed, the error model's E and X entries kept, without which the planner has no plans):
#     plans end near 4096, and sizes beyond it split once or twice;
#   - the full calibration with FMM_MEM_FRACTION=0.07, 7% of the memory allowed for the matrices
#     and the workspace (4.5 GB of 64): plans whose workspace does not fit split, or fall back to
#     the GEMM where the matrices alone do not fit;
#   - the full calibration at 16000, beyond its range, where the split runs in normal use;
#   - the last two with the GPU build (Rust --features gpu against libfmm_gpu.a).
# About 3 minutes; needs about 25 GB at 16000.
#   ./run_split_crosscheck.sh [results/rust_split_crosscheck_$(date +%F).txt]
cd "$(dirname "$0")" || exit 1
HERE=$PWD
OUT=${1:-results/rust_split_crosscheck_$(date +%F).txt}
ERR=build/split_crosscheck.err
CUT=build/calib_cut
mkdir -p "$CUT"
for p in f32 f64; do
    awk '/^#/ || $1 ~ /^[EX]/ || ($2 <= 1024 && $3 <= 1024 && $4 <= 1024)' results/calib5_$p.txt > "$CUT/calib5_$p.txt"
done
echo "# the classical split, Rust against C: plans, predicted times, results bit for bit; $(date '+%Y-%m-%d %H:%M'); $(sysctl -n machdep.cpu.brand_string); ai_accel $(git -C .. rev-parse --short HEAD) + working tree" > "$OUT"
make build/libfmm.a build/libfmm_gpu.a > "$ERR" 2>&1 || { echo "# make failed" >> "$OUT"; exit 1; }
bad=0
stage() {   # title, cargo features, calibration directory, extra environment ("" for none), sizes
    local title=$1 feat=$2 dir=$3 extra=$4
    shift 4
    echo "## $title  [FMM_CALIB_DIR=$dir${extra:+ $extra}; features $feat; sizes $*]  $(date '+%H:%M')" >> "$OUT"
    (cd rust && env FMM_CALIB_DIR="$HERE/$dir" ${extra:+"$extra"} cargo run --release --features "$feat" --bin crosscheck "$@" >> "../$OUT" 2>> "../$ERR")
    local rc=$?
    echo "# exit $rc  $(date '+%H:%M')" >> "$OUT"
    [ $rc -eq 0 ] || bad=1
}
stage "a calibration cut off at 1024: sizes beyond its plans split once or twice" cbench "$CUT" "" 1500 3000 5000 6000 9000 12000
stage "the full calibration with 7% of the memory allowed: plans that do not fit" cbench results FMM_MEM_FRACTION=0.07 5000 6912 9000 13824
stage "the full calibration, beyond its range" cbench results "" 16000
stage "with the GPU, 7% of the memory allowed" cbench,gpu results FMM_MEM_FRACTION=0.07 6912 9000
stage "with the GPU, beyond the range" cbench,gpu results "" 16000
echo "# done $(date '+%H:%M'); $(grep -c 'results identical' "$OUT") cases identical of $(grep -c '^f[36][24] ' "$OUT"), $(grep -c ' C2/' "$OUT") of them split" >> "$OUT"
exit $bad
