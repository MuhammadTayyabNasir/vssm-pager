#!/bin/bash
# Round 29: Kaggle allows 2 GPU jobs per account. Push each waiting job when its lane's first job ends, then watch them.
# Usage: bash tools/kaggle/chain_r29.sh   (lanes fair1->fair3, fair2->fair4 on account 1; fair5->fair7, fair6->fair8 on account 2)
cd "$(dirname "$0")/../.."
L=results/queue_logs/round29_b.log
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
declare -A own=([1]=justtayyab [2]=muhammadmobeennasir)
lane() { A=$1; B=$2; a=$3
  while :; do
    s=$(k $a kernels status ${own[$a]}/vssm-pager-r4$A 2>&1 | tail -1 | grep -oE 'COMPLETE|ERROR|CANCEL[A-Z_]*')
    [ -n "$s" ] && break; sleep 300
  done
  for t in 1 2 3 4 5 6; do
    o=$(k $a kernels push -p "$(cygpath -w tools/kaggle/k$a/vssm-pager-r4$B)" 2>&1 | tail -1)
    echo "$(date '+%F %T') chain push $B after $A $s: $o" >> $L
    echo "$o" | grep -q "successfully pushed" && return; sleep 300
  done
}
lane fair1 fair3 1 & lane fair2 fair4 1 & lane fair5 fair7 2 & lane fair6 fair8 2 &
wait
RD=round29 bash tools/kaggle/watch_r25.sh fair3:1 fair4:1 fair7:2 fair8:2
