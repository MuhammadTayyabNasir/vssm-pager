#!/bin/bash
# Round 8 watcher (2026-11-23). Downloads finished kernels into kaggle_out_r8/<job>/ and pushes queued jobs when an
# account has a free slot (max 2 running/queued per account). Usage: bash watch_r8.sh "acct:job ..." "acct:job ..."
#   $1 = jobs already pushed, $2 = jobs to push later (in order). acct 1 = justtayyab, 2 = muhammadmobeennasir.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=kaggle_out_r8; mkdir -p $O
own() { [ $1 = 2 ] && echo muhammadmobeennasir || echo justtayyab; }
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
active="$1"; todo="$2"
while [ -n "$active$todo" ]; do
  still=""
  for x in $active; do a=${x%%:*}; j=${x#*:}; ref=$(own $a)/vssm-pager-r4$j
    s=$(k $a kernels status $ref 2>&1 | tail -1)
    if echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL"; then
      mkdir -p $O/$j; for t in 1 2 3; do k $a kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
      echo "$(date +%T) $j finished: $s"
      grep -h "^\[notes\]\|^\[teamup\]\|^\[mab\]\|^  diag\|^  vs\|failed stages\|Traceback\|Error" $O/$j/pager_rwkv7_r4$j.log 2>/dev/null | cut -c1-900
    else still="$still $x"; fi
  done
  active="$still"; rest=""
  for x in $todo; do a=${x%%:*}; j=${x#*:}
    n=$(for y in $active; do echo ${y%%:*}; done | grep -c "^$a$")
    if [ $n -lt 2 ]; then
      out=$(k $a kernels push -p "$(cygpath -w tools/kaggle/vssm-pager-r4$j)" 2>&1 | tail -1); echo "$(date +%T) push $x: $out"
      echo "$out" | grep -q "successfully" && active="$active $x" || rest="$rest $x"
    else rest="$rest $x"; fi
  done
  todo="$rest"
  [ -n "$active$todo" ] && sleep 150
done
echo ALLDONE
