#!/bin/bash
# Round 7b watcher (2026-11-22): justtayyab gsmoke -> if it passes, push ga3x32; download gsmoke, ga2x32, ga3x32
# into kaggle_out_r7/<job>/. Account 1 only (plain kaggle key).
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=kaggle_out_r7
wait_get() { ref=$1; j=$2
  while true; do s=$(kaggle kernels status $ref 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 120; done
  mkdir -p $O/$j; for t in 1 2 3; do kaggle kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
  echo "$(date +%T) $j finished: $(echo "$s" | tail -1)"
  grep -h "^\[notes\]\|^  diag\|^  vs \|failed stages\|Traceback\|Error" $O/$j/pager_rwkv7_r4$j.log | cut -c1-800; }
( wait_get justtayyab/vssm-pager-r4gsmoke gsmoke
  if grep -q "failed stages: none" $O/gsmoke/pager_rwkv7_r4gsmoke.log && grep -q "graph_auto:" $O/gsmoke/pager_rwkv7_r4gsmoke.log; then
    kaggle kernels push -p "$(cygpath -w tools/kaggle/vssm-pager-r4ga3x32)" 2>&1 | tail -1
    wait_get justtayyab/vssm-pager-r4ga3x32 ga3x32
  else echo "SMOKE FAILED - ga3x32 not pushed"; fi ) &
wait_get justtayyab/vssm-pager-r4ga2x32 ga2x32 &
wait; echo ALLDONE
