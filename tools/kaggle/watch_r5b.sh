#!/bin/bash
# Round 5b re-run watcher (2026-11-16 22:24): v1 runs sat QUEUED ~2 h and were cancelled by the user; v2 pushed.
cd /c/Users/dell/Downloads/research_paper/vssm_pager; . tools/kaggle/k2env.sh
A=muhammadmobeennasir; O=$PWD/kaggle_out_r5
w() { while true; do s=$($K2 kernels status $A/vssm-pager-r4$1 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR" && break; sleep 300; done
  rm -rf $O/$1; mkdir -p $O/$1
  for t in 1 2 3; do $K2 kernels output $A/vssm-pager-r4$1 -p "$(cygpath -w $O/$1)" -o >/dev/null 2>&1 && break; sleep 20; done
  find $O/$1 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  echo "$(date +%T) $1 v2 finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR')"
  grep -h "^\[teamup\]\|^  any \|^  vs \|failed stages\|Traceback" $O/$1/pager_rwkv7_r4$1.log 2>/dev/null | cut -c1-700; }
w tq1x128a & w tq1x128b & wait; echo ALLDONE
