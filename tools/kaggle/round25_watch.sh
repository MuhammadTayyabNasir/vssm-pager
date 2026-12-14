#!/bin/bash
# Round 25 Stage A2 watcher: poll lbm1 (account 1) and lbm2, lbm3 (account 2) until all end; download each output
# when it ends and print its summary lines.
cd "$(dirname "$0")/../.."
L=results/queue_logs/round25.log
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
declare -A acc=([lbm1]=1 [lbm2]=2 [lbm3]=2) own=([1]=justtayyab [2]=muhammadmobeennasir) done
while [ ${#done[@]} -lt 3 ]; do
  for j in lbm1 lbm2 lbm3; do
    [ -n "${done[$j]}" ] && continue
    a=${acc[$j]}; ref=${own[$a]}/vssm-pager-r4$j
    s=$(k $a kernels status $ref 2>&1 | tail -1 | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED')
    echo "$(date '+%F %T') $j ${s:-unknown}" >> $L
    case "$s" in COMPLETE|ERROR|CANCEL*)
      done[$j]=$s; O=results/raw/round25/$j; mkdir -p $O
      k $a kernels output $ref -p "$(cygpath -w $O)" -o > /dev/null 2>&1
      echo "$j $s"; grep -hE "\[lbmus\]|LongBench F1|em \(first|oprm_f diag|A2 rule|failed stages|Traceback" $O/*.log | head -12;;
    esac
  done
  [ ${#done[@]} -lt 3 ] && sleep 300
done
