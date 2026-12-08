#!/bin/bash
# addition counts for BitNet-shaped ternary matrices: random, real (bitnet-b1.58-2B-4T, unpacked by
# bitnet_unpack.py to ~/models/bitnet-i8) and shuffled real (no-structure control).  Each call is capped at
# 40 min by perl's alarm.
cd "$(dirname "$0")/.." || exit 1
T=./fastmm/rust/target/release/ternadd   # cargo build --release --bin ternadd in fastmm/rust
D=~/models/bitnet-i8
R=ternary/results/ternadd_counts_2026-12-07.txt
cap() { perl -e 'alarm 2400; exec @ARGV' "$@"; }
echo "# ternadd counts $(git rev-parse --short HEAD)+ternadd (uncommitted) $(date)" > $R
TB="--tables 2,3,4,5,6,7,8,9,10,12"
cap $T --random 6912 2560 0.40 1 --label random_6912x2560_z0.40 $TB --cse 8,16,32,64,128 >> $R 2>&1
cap $T --file $D/L14_gate_proj_6912x2560.i8 6912 2560 --label L14_gate $TB --cse 8,16,32,64,128 >> $R 2>&1
cap $T --file $D/L14_gate_proj_6912x2560.i8 6912 2560 --shuffle all --label L14_gate_shuffled $TB --cse 16,64 >> $R 2>&1
cap $T --file $D/L14_gate_proj_6912x2560.i8 6912 2560 --perm 1 --label L14_gate_colperm $TB --cse 16,64 >> $R 2>&1
cap $T --random 2560 6912 0.40 2 --label random_2560x6912_z0.40 $TB --cse 8,16,32,64 >> $R 2>&1
cap $T --file $D/L14_down_proj_2560x6912.i8 2560 6912 --label L14_down $TB --cse 8,16,32,64 >> $R 2>&1
cap $T --random 2560 2560 0.51 3 --label random_2560x2560_z0.51 $TB --cse 8,16,32,64 >> $R 2>&1
cap $T --file $D/L14_q_proj_2560x2560.i8 2560 2560 --label L14_q $TB --cse 8,16,32,64 >> $R 2>&1
for L in 0 29; do
  cap $T --file $D/L${L}_gate_proj_6912x2560.i8 6912 2560 --label L${L}_gate --tables 6,7,8,9 --cse 16,64 >> $R 2>&1
done
cap $T --random 6912 2560 0.40 1 --label random_6912x2560_z0.40 --tables 8 --cse 256 --maxgroups 4 --threads 4 >> $R 2>&1
cap $T --file $D/L14_gate_proj_6912x2560.i8 6912 2560 --label L14_gate --tables 8 --cse 256 --maxgroups 4 --threads 4 >> $R 2>&1
echo "# TERNADD_DONE $(date)" >> $R
