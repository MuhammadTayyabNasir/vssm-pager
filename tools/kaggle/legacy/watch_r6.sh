#!/bin/bash
# Round 6 watcher (2026-11-17): split-question jobs sq2a (justtayyab) and sq2b (muhammadmobeennasir).
cd /c/Users/dell/Downloads/research_paper/vssm_pager; . tools/kaggle/k2env.sh
O=$PWD/kaggle_out_r6
w() { cli=$1; ref=$2; j=$3
  while true; do s=$($cli kernels status $ref 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 120; done
  mkdir -p $O/$j
  for t in 1 2 3; do $cli kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
  find $O/$j -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  echo "$(date +%T) $j finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z]*')"
  grep -h "^\[split\]\|^  diag\|^  vs \|failed stages\|Traceback" $O/$j/pager_rwkv7_r4$j.log 2>/dev/null | cut -c1-700; }
w kaggle justtayyab/vssm-pager-r4sq2a sq2a & w "$K2" muhammadmobeennasir/vssm-pager-r4sq2b sq2b & wait; echo ALLDONE
