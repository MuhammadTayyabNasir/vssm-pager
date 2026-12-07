#!/bin/bash
# Round 7 watcher (2026-11-22): four notebooks, two per account. Account 1 (justtayyab) uses the default key, so its
# calls run WITHOUT k2env; account 2 calls run inside a subshell that sources k2env. (The Round 6 watcher mixed them
# and could never read justtayyab's status.)
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=$PWD/kaggle_out_r7
w() { acct=$1; ref=$2; j=$3
  k() { if [ $acct = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
  while true; do s=$(k kernels status $ref 2>&1); echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break; sleep 180; done
  mkdir -p $O/$j
  for t in 1 2 3; do k kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
  echo "$(date +%T) $j finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z]*')"
  grep -h "^\[notes\]\|^  diag\|^  vs \|failed stages\|Traceback" $O/$j/pager_rwkv7_r4$j.log 2>/dev/null | cut -c1-800; }
w 1 justtayyab/vssm-pager-r4nq2x32 nq2x32 &
w 1 justtayyab/vssm-pager-r4nq1x32 nq1x32 &
w 2 muhammadmobeennasir/vssm-pager-r4nq3x32 nq3x32 &
w 2 muhammadmobeennasir/vssm-pager-r4nq2x128 nq2x128 &
wait; echo ALLDONE
