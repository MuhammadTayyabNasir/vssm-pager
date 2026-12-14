#!/bin/bash
# Round 25 Stage A3 watcher: poll ofd1, ofd2 (account 1) and ofd3, ofd4 (account 2) until all end; download each output
# when it ends and print its summary lines.
cd "$(dirname "$0")/../.."
L=results/queue_logs/round25_a3.log
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
declare -A acc=([ofd1]=1 [ofd2]=1 [ofd3]=2 [ofd4]=2) own=([1]=justtayyab [2]=muhammadmobeennasir) done
while [ ${#done[@]} -lt 4 ]; do
  for j in ofd1 ofd2 ofd3 ofd4; do
    [ -n "${done[$j]}" ] && continue
    a=${acc[$j]}; ref=${own[$a]}/vssm-pager-r4$j
    s=$(k $a kernels status $ref 2>&1 | tail -1 | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED')
    echo "$(date '+%F %T') $j ${s:-unknown}" >> $L
    case "$s" in COMPLETE|ERROR|CANCEL*)
      done[$j]=$s; O=results/raw/round25/$j; mkdir -p $O
      k $a kernels output $ref -p "$(cygpath -w $O)" -o > /dev/null 2>&1
      echo "$j $s"; grep -hE "\[ofdev\]|  em:|Error share|failed stages|Traceback" $O/*.log | head -14;;
    esac
  done
  [ ${#done[@]} -lt 4 ] && sleep 300
done
