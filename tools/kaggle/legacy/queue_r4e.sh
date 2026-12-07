#!/bin/bash
# Round 4 queue part e (2026-11-15 18:45): second Kaggle account (muhammadmobeennasir), 30 GPU h.
# extra jobs on the 2nd account; waits for free slots (retries push every 3 min).
cd /c/Users/dell/Downloads/research_paper/vssm_pager
R=$PWD
. tools/kaggle/k2env.sh
A=muhammadmobeennasir
O=$R/kaggle_out_r4
fetch() {
  while true; do
    s=$($K2 kernels status $A/vssm-pager-r4$1 2>&1)
    echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break
    sleep 240
  done
  mkdir -p $O/$1
  for t in 1 2 3; do $K2 kernels output $A/vssm-pager-r4$1 -p "$(cygpath -w $O/$1)" -o >/dev/null 2>&1 && break; sleep 20; done
  find $O/$1 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  echo "$(date +%T) $1 finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z]*')"
  grep -h "^\[babi\]\|^\[oprm\]\|^\[diag\]\|^  vs \|^  pairs\|failed stages\|Traceback" $O/$1/pager_rwkv7_r4$1.log 2>/dev/null | cut -c1-700
}

for j in fresh24 b16q1 fresh28 b32q3; do
  n=0
  while true; do
    out=$($K2 kernels push -p "$(cygpath -w $R/tools/kaggle/vssm-pager-r4$j)" 2>&1)
    echo "$out" | grep -q successfully && break
    n=$((n+1)); [ $n = 1 ] && echo "$(date +%T) waiting to push $j: $(echo "$out" | tail -1 | cut -c1-200)"
    sleep 180
  done
  echo "$(date +%T) pushed $j"
  ( sleep 120; fetch $j ) &
  sleep 60
done
wait
echo ALLDONE
