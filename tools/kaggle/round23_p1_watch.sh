#!/bin/bash
# Round 23 P1 watcher: waits for justtayyab/vssm-pager-r4mqp1a and muhammadmobeennasir/vssm-pager-r4mqp1b, downloads both, runs stats_r23.py.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=results/raw/round23
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
declare -A done
while [ ${#done[@]} -lt 2 ]; do
  for x in 1:justtayyab:mqp1a 2:muhammadmobeennasir:mqp1b; do
    IFS=: read a o j <<<"$x"; [ -n "${done[$j]}" ] && continue
    s=$(k $a kernels status $o/vssm-pager-r4$j 2>&1 | tail -1 | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED" | head -1)
    echo "$(date '+%m-%d %H:%M') $j $s"
    case "$s" in COMPLETE|ERROR|CANCEL*) mkdir -p $O/$j; k $a kernels output $o/vssm-pager-r4$j -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1; done[$j]=$s
      grep -hE "^\[mhqa\]|failed stages" $O/$j/pager_rwkv7_r4$j.log;; esac
  done
  [ ${#done[@]} -lt 2 ] && sleep 600
done
PYTHONIOENCODING=utf-8 python tools/stats/stats_r23.py > $O/stats_r23.txt 2>&1; head -12 $O/stats_r23.txt
