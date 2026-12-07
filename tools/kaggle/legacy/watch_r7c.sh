#!/bin/bash
# Round 7c (2026-11-22 ~16:50): ga3x32 sat QUEUED on justtayyab ~2.5 h; a copy was pushed to muhammadmobeennasir.
# Report when either copy starts running (so the user can cancel the other on the website), then download the
# account-2 copy into kaggle_out_r7/ga3x32_k2/ (the account-1 copy is still handled by watch_r7b.sh).
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=kaggle_out_r7; j=ga3x32_k2; ref=muhammadmobeennasir/vssm-pager-r4ga3x32
k2() { ( . tools/kaggle/k2env.sh; $K2 "$@" ); }
said=0
while true; do
  s2=$(k2 kernels status $ref 2>&1 | tail -1); s1=$(kaggle kernels status justtayyab/vssm-pager-r4ga3x32 2>&1 | tail -1)
  if [ $said = 0 ] && echo "$s1$s2" | grep -q RUNNING; then echo "$(date +%T) STARTED: acct1=[$s1] acct2=[$s2]"; said=1; fi
  echo "$s2" | grep -qE "COMPLETE|ERROR|CANCEL" && break
  echo "$s1" | grep -qE "COMPLETE|ERROR" && echo "$(date +%T) account-1 copy finished first: [$s1]" && break
  sleep 120
done
mkdir -p $O/$j
if echo "$s2" | grep -qE "COMPLETE|ERROR"; then
  for t in 1 2 3; do k2 kernels output $ref -p "$(cygpath -w $O/$j)" -o >/dev/null 2>&1 && break; sleep 20; done
  echo "$(date +%T) $j finished: $s2"
  grep -h "^\[notes\]\|^  diag\|^  vs \|failed stages\|Traceback" $O/$j/pager_rwkv7_r4ga3x32.log | cut -c1-800
fi
echo ALLDONE
