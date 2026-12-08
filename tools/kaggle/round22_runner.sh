#!/bin/bash
# Round 22 runner (2026-12-08 21:20, after the quota amendment in DATA.md). Pushes cf1x8k to account 2 when one of
# cf4x2k / cf5x2k finishes, and cf2x8k to account 1 when cf3x2k finishes and cf12x8k has been cancelled. Downloads every
# finished job into results/raw/round08_21/<job>/. Exits at once (exit 3) if the withdrawn cf12x8k starts running.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=results/raw/round08_21
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
own() { [ $1 = 2 ] && echo muhammadmobeennasir || echo justtayyab; }
st() { k $1 kernels status $(own $1)/vssm-pager-r4$2 2>&1 | tail -1 | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED" | head -1; }
get() { mkdir -p $O/$2; k $1 kernels output $(own $1)/vssm-pager-r4$2 -p "$(cygpath -w $O/$2)" -o >/dev/null 2>&1
        echo "$(date +%H:%M) downloaded $2: $(grep -hE '^\[oprmsweep\]|^\[mfgold\]|failed stages' $O/$2/*.log 2>/dev/null | tr '\n' ' ' | cut -c1-400)"; }
push() { echo "$(date +%H:%M) push $2: $(k $1 kernels push -p "$(cygpath -w tools/kaggle/k$1/vssm-pager-r4$2)" 2>&1 | tail -1)"; }
declare -A done; p1=0; p2=0
while :; do
  s12=$(st 1 cf12x8k)
  [ "$s12" = RUNNING ] && { echo "$(date +%H:%M) WARNING: withdrawn cf12x8k is RUNNING; stop it on Kaggle"; exit 3; }
  for x in 1:cf3x2k 2:cf4x2k 2:cf5x2k 2:cf1x8k 1:cf2x8k; do
    a=${x%%:*}; j=${x#*:}; [ -n "${done[$j]}" ] && continue
    [ $j = cf1x8k ] && [ $p1 = 0 ] && continue; [ $j = cf2x8k ] && [ $p2 = 0 ] && continue
    s=$(st $a $j); case "$s" in COMPLETE|ERROR|CANCEL*) echo "$(date +%H:%M) $j $s"; get $a $j; done[$j]=1;; esac
  done
  if [ $p1 = 0 ] && { [ -n "${done[cf4x2k]}" ] || [ -n "${done[cf5x2k]}" ]; }; then push 2 cf1x8k; p1=1; fi
  if [ $p2 = 0 ] && [ -n "${done[cf3x2k]}" ] && echo "$s12" | grep -qE "CANCEL|ERROR|COMPLETE"; then push 1 cf2x8k; p2=1; fi
  [ ${#done[@]} -ge 5 ] && break
  sleep 300
done
PYTHONIOENCODING=utf-8 python tools/stats/stats_r22.py > $O/stats_r22.txt 2>&1; cat $O/stats_r22.txt
