#!/bin/bash
# Round 24 watcher: poll rprobe (account 1) until it ends, download output, print the result lines.
cd "$(dirname "$0")/../.."
O=results/raw/round24/rprobe; L=results/queue_logs/round24.log
while true; do
  s=$(kaggle kernels status justtayyab/vssm-pager-r4rprobe 2>&1 | tail -1 | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED')
  echo "$(date '+%F %T') rprobe ${s:-unknown}" >> $L
  case "$s" in COMPLETE|ERROR|CANCEL*) break;; esac
  sleep 300
done
mkdir -p $O; kaggle kernels output justtayyab/vssm-pager-r4rprobe -p "$(cygpath -w $O)" -o > /dev/null 2>&1
echo "rprobe $s"; grep -hE "^\s+(NAME|SUBJ|OBJ|VERB) |rule \(|\[roleprobe\]|failed stages|Error|assert" $O/pager_rwkv7_r4rprobe.log | head -20
