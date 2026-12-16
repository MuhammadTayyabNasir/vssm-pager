#!/bin/bash
# Round 25 Stage B watcher. Usage: bash tools/kaggle/watch_r25.sh <job>:<account> ...   (account 1 or 2)
# Polls every 300 s, downloads each job's output when it ends, prints its summary lines.
cd "$(dirname "$0")/../.."
RD=${RD:-round25}; L=results/queue_logs/${RD}_b.log   # RD=round26 for the Round 26 job
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
declare -A own=([1]=justtayyab [2]=muhammadmobeennasir) done
while [ ${#done[@]} -lt $# ]; do
  for x in "$@"; do
    j=${x%%:*}; a=${x##*:}
    [ -n "${done[$j]}" ] && continue
    ref=${own[$a]}/vssm-pager-r4$j
    s=$(k $a kernels status $ref 2>&1 | tail -1 | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED')
    echo "$(date '+%F %T') $j ${s:-unknown}" >> $L
    case "$s" in COMPLETE|ERROR|CANCEL*)
      done[$j]=$s; O=results/raw/$RD/$j; mkdir -p $O
      k $a kernels output $ref -p "$(cygpath -w $O)" -o > /dev/null 2>&1
      echo "$j $s"; grep -hE "\[oftest\] (n=|time budget)|failed stages|Traceback" $O/*.log | grep -v stream_name | head -20;;
    esac
  done
  [ ${#done[@]} -lt $# ] && sleep 300
done
exit 0
