#!/bin/bash
# Round 7d watcher (2026-11-22): justtayyab bsmoke -> if it passes, push bq2x32 + bq3x32 on muhammadmobeennasir;
# download everything into kaggle_out_r7/<job>/.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=kaggle_out_r7
k() { acct=$1; shift; if [ $acct = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
wait_get() { acct=$1; ref=$2; j=$3
  while true; do s=$(k $acct kernels status $ref 2>&1 | tail -1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 150; done
  mkdir -p $O/$j; for t in 1 2 3; do k $acct kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
  echo "$(date +%T) $j finished: $s"
  grep -h "^\[notes\]\|^  diag\|^  vs \|failed stages\|Traceback\|Error" $O/$j/pager_rwkv7_r4$j.log | cut -c1-900; }
wait_get 1 justtayyab/vssm-pager-r4bsmoke bsmoke
if grep -q "failed stages: none" $O/bsmoke/pager_rwkv7_r4bsmoke.log && grep -q "bm25_prf:" $O/bsmoke/pager_rwkv7_r4bsmoke.log; then
  for j in bq2x32 bq3x32; do k 2 kernels push -p "$(cygpath -w tools/kaggle/vssm-pager-r4$j)" 2>&1 | tail -1; done
  wait_get 2 muhammadmobeennasir/vssm-pager-r4bq2x32 bq2x32 &
  wait_get 2 muhammadmobeennasir/vssm-pager-r4bq3x32 bq3x32 &
  wait
else echo "SMOKE FAILED - bq2x32/bq3x32 not pushed"; fi
echo ALLDONE
