#!/bin/bash
# Round 4 queue, resumed after the laptop froze (2026-11-15 12:30): downloads babia + oprm when they finish,
# pushes babib, fresh12, sp4ka, sp4kb as GPU slots free up, downloads each to kaggle_out_r4/<job>/.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
K=~/.local/bin/kaggle.exe
O=kaggle_out_r4
fetch() {
  while true; do
    s=$($K kernels status justtayyab/vssm-pager-r4$1 2>&1)
    echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break
    sleep 240
  done
  mkdir -p $O/$1
  for t in 1 2 3; do $K kernels output justtayyab/vssm-pager-r4$1 -p $O/$1 -o >/dev/null 2>&1 && break; sleep 20; done
  find $O/$1 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  echo "$(date +%T) $1 finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z]*')"
  grep -h "^\[babi\]\|^\[oprm\]\|^\[diag\]\|^  vs \|^  pairs\|failed stages\|Traceback" $O/$1/pager_rwkv7_r4$1.log 2>/dev/null | cut -c1-700
}
( fetch babia ) &
( fetch oprm ) &
for j in babib fresh12 sp4ka sp4kb; do
  while true; do
    out=$($K kernels push -p tools/kaggle/vssm-pager-r4$j 2>&1)
    echo "$out" | grep -q successfully && break
    sleep 180
  done
  echo "$(date +%T) pushed $j"
  ( sleep 120; fetch $j ) &
  sleep 60
done
wait
echo ALLDONE
