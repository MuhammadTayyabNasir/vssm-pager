#!/bin/bash
# Round 8 watcher v2 (2026-11-23). Tracks running kernels on both accounts, downloads finished ones into
# results/raw/round08_21/<job>/, and pushes queued jobs to whichever account has a free slot (Kaggle counts queued runs
# toward the 2-per-account limit). Kernel folders per account: tools/kaggle/k1/ and tools/kaggle/k2/.
# Usage: bash watch_jobs.sh "<acct:job running...>" "<job todo, in order>"
# A todo job written gate=<smoke>:<job> is pushed only after <smoke> finished with "failed stages: none".
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=results/raw/round08_21; mkdir -p $O
own() { [ $1 = 2 ] && echo muhammadmobeennasir || echo justtayyab; }
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
active="$1"; todo="$2"
while [ -n "$active$todo" ]; do
  still=""
  for x in $active; do a=${x%%:*}; j=${x#*:}; ref=$(own $a)/vssm-pager-r4$j
    s=$(k $a kernels status $ref 2>&1 | tail -1)
    if echo "$s" | grep -qE "COMPLETE|ERROR|CANCEL"; then
      mkdir -p $O/$j; for t in 1 2 3; do k $a kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
      echo "$(date +%T) $j finished ($(own $a)): $s"
      grep -h "^\[mfgold\]\|^  pairs\|^\[cost\]\|^  once\|^  per question\|^  tokens\|^  peak\|^  stored\|^\[ruler\]\|^\[notes\]\|^\[teamup\]\|^\[mab\] \[\|^\[mab\] row\|^\[mab\] using\|^\[mab\].*n=\|^  diag\|^  vs\|failed stages\|Traceback\|Error" $O/$j/pager_rwkv7_r4$j.log 2>/dev/null | cut -c1-900
    else still="$still $x"; fi
  done
  active="$still"; rest=""
  for x in $todo; do
    j=$x; gate=""
    case $x in gate=*) gate=${x#gate=}; gate=${gate%%:*}; j=${x##*:};; esac
    if [ -n "$gate" ]; then
      if ! [ -f $O/$gate/pager_rwkv7_r4$gate.log ]; then rest="$rest $x"; continue; fi
      if ! grep -q "failed stages: none" $O/$gate/pager_rwkv7_r4$gate.log; then echo "$(date +%T) gate $gate failed - $j dropped"; continue; fi
    fi
    pushed=0
    for a in 1 2; do
      n=$(for y in $active; do echo ${y%%:*}; done | grep -c "^$a$")
      [ $n -ge 2 ] && continue
      out=$(k $a kernels push -p "$(cygpath -w tools/kaggle/k$a/vssm-pager-r4$j)" 2>&1 | tail -1)
      echo "$(date +%T) push $j -> $(own $a): $out"
      if echo "$out" | grep -q "successfully"; then active="$active $a:$j"; pushed=1; break; fi
    done
    [ $pushed = 0 ] && rest="$rest $x"
  done
  todo="$rest"
  [ -n "$active$todo" ] && sleep 150
done
echo ALLDONE
