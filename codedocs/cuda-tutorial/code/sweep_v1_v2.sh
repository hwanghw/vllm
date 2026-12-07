#!/bin/bash
# sweep_v1_v2.sh [./run_original] — time the ORIGINAL 2024 v1 and v2 kernels over context length x batch size.
# Each time is the median of N calls, measured twice:
#   cold: the L2 cache is flushed before every call (run_original --cold), as in a real model,
#         where the other layers evict this layer's K/V between two decode steps;
#   warm: the same call repeated, so K/V that fit in L2 (36 MiB here) are read from L2.
# Prints CSV: batch,seq_len,heuristic,v1_cold_us,v2_cold_us,cold_speedup,v1_warm_us,v2_warm_us,warm_speedup
# (v1 "fail" = launch refused: shared memory too small)
BIN=${1:-./run_original}
t() { $BIN --no-ref --num-seqs $1 --seq-len $2 --force-v $3 --iters $4 $5 2>&1 | sed -n 's/^time \([0-9.]*\) us.*/\1/p'; }
sp() { [ -z "$1" ] && echo - || awk -v a=$1 -v c=$2 'BEGIN{printf "%.2f", a/c}'; }
echo "batch,seq_len,heuristic,v1_cold_us,v2_cold_us,cold_speedup,v1_warm_us,v2_warm_us,warm_speedup"
for b in 1 8 64; do
  for L in 512 1024 2048 4096 8192 16384 32768; do
    [ $((b * L)) -gt 524288 ] && continue                  # keep K+V under ~2 GiB
    it=$(( 2000000 / (b * L) )); [ $it -lt 10 ] && it=10; [ $it -gt 200 ] && it=200
    h=$($BIN --no-ref --num-seqs $b --seq-len $L | sed -n 's/.*would pick \(v[12]\).*/\1/p')
    c1=$(t $b $L 1 $it --cold); c2=$(t $b $L 2 $it --cold)
    w1=$(t $b $L 1 $it); w2=$(t $b $L 2 $it)
    echo "$b,$L,$h,${c1:-fail},$c2,$(sp "$c1" $c2),${w1:-fail},$w2,$(sp "$w1" $w2)"
  done
done
