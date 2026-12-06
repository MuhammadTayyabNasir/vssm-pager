#!/bin/bash
# Round 4 queue (2026-11-15): smoke + fresh8 are pushed by hand; this waits for the smoke test, stops if it
# failed, then pushes the remaining jobs whenever one of Kaggle's 2 GPU slots is free, and downloads every
# finished job's outputs to kaggle_out_r4/<job>/.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
K=~/.local/bin/kaggle.exe
O=kaggle_out_r4
mkdir -p $O
fetch() {   # wait for job $1 to finish, then download it
  while true; do
    s=$($K kernels status justtayyab/vssm-pager-r4$1 2>&1)
    echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL" && break
    sleep 240
  done
  mkdir -p $O/$1
  for t in 1 2 3; do $K kernels output justtayyab/vssm-pager-r4$1 -p $O/$1 -o >/dev/null 2>&1 && break; sleep 20; done
  find $O/$1 -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
  echo "$(date +%T) $1 finished: $(echo "$s" | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z]*')"
  grep -h "^\[throughput\]\|^\[babi\]\|^\[oprm\]\|^\[diag\]\|  vs \|  pairs\|failed stages\|Traceback\|Error" $O/$1/*.log 2>/dev/null | cut -c1-700
}
fetch smoke
grep -q "failed stages: none" $O/smoke/*.log || { echo "SMOKE FAILED - queue stopped"; echo ALLDONE; exit 0; }
for j in babia oprm babib fresh12 sp4ka sp4kb; do
  while true; do
    out=$($K kernels push -p tools/kaggle/vssm-pager-r4$j 2>&1)
    echo "$out" | grep -q successfully && break
    sleep 180
  done
  echo "$(date +%T) pushed $j"
  ( sleep 120; fetch $j ) &
  sleep 60
done
fetch fresh8
wait
echo ALLDONE
