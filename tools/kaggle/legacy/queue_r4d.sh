#!/bin/bash
# Round 4 queue part d (2026-11-15 18:30): second Kaggle account (muhammadmobeennasir), 30 GPU h.
# fresh16 already pushed by hand; pushes b64a, fresh20, b64b as the 2 GPU slots free up; downloads each to kaggle_out_r4/<job>/.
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
( fetch fresh16 ) &
for j in b64a fresh20 b64b; do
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
