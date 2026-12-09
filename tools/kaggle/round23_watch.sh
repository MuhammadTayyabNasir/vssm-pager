#!/bin/bash
# Round 23 watcher: bash tools/kaggle/round23_watch.sh <job>; waits for justtayyab/vssm-pager-r4<job>, downloads it to results/raw/round23/<job>/.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
J=${1:?job name}
O=results/raw/round23/$J; mkdir -p $O
while :; do
  s=$(kaggle kernels status justtayyab/vssm-pager-r4$J 2>&1 | tail -1 | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED" | head -1)
  echo "$(date +%H:%M) $s"
  case "$s" in COMPLETE|ERROR|CANCEL*) break;; esac
  sleep 240
done
kaggle kernels output justtayyab/vssm-pager-r4$J -p "$(cygpath -w $O)" -o >/dev/null 2>&1
grep -hE "^\[mhqa\]|^    \[|^        |  diag|failed stages|Error|Traceback" $O/*.log | head -150
