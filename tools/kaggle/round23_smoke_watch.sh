#!/bin/bash
# Round 23 smoke watcher (smoke 2, revised code): waits for justtayyab/vssm-pager-r4mqsmoke2, downloads it to results/raw/round23/mqsmoke2/.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=results/raw/round23/mqsmoke2; mkdir -p $O
while :; do
  s=$(kaggle kernels status justtayyab/vssm-pager-r4mqsmoke2 2>&1 | tail -1 | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED" | head -1)
  echo "$(date +%H:%M) $s"
  case "$s" in COMPLETE|ERROR|CANCEL*) break;; esac
  sleep 240
done
kaggle kernels output justtayyab/vssm-pager-r4mqsmoke2 -p "$(cygpath -w $O)" -o >/dev/null 2>&1
grep -hE "^\[mhqa\]|^    \[|^        |  diag|failed stages|Error|Traceback" $O/*.log | head -150
