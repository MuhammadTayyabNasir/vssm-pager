#!/bin/bash
# Round 23 runner (written 2026-12-11 23:10 PST, pre-registered in DATA.md). Usage: bash tools/kaggle/round23_runner.sh <start epoch>
# 1. Sleeps until <start epoch> (just after the weekly GPU quota reset).
# 2. Pushes mqdev + mqs1 (account 1, justtayyab) and mqs2 + mqs3 (account 2); a push refused for quota is retried every 20 min.
# 3. When mqdev is COMPLETE: picks OPRM's size by the pre-registered rule (higher dev em over the 20 dev questions, tie -> 8K;
#    stops with exit 4 if mqdev failed or has fewer than 20 rows), builds mqp1a (account 1) and mqp1b (account 2) with that size,
#    pushes mqp1a at once and mqp1b once account 2 has a free session (mqs2 or mqs3 finished).
# 4. Downloads every finished job to results/raw/round23/<job>/; at the end runs tools/stats/stats_r23.py.
# Never cancels or deletes anything on Kaggle.
cd /c/Users/dell/Downloads/research_paper/vssm_pager
O=results/raw/round23
k() { a=$1; shift; if [ $a = 2 ]; then ( . tools/kaggle/k2env.sh; $K2 "$@" ); else kaggle "$@"; fi; }
own() { [ $1 = 2 ] && echo muhammadmobeennasir || echo justtayyab; }
st() { k $1 kernels status $(own $1)/vssm-pager-r4$2 2>&1 | tail -1 | grep -oE "COMPLETE|ERROR|CANCEL[A-Z_]*|RUNNING|QUEUED" | head -1; }
get() { mkdir -p $O/$2; k $1 kernels output $(own $1)/vssm-pager-r4$2 -p "$(cygpath -w $O/$2)" -o >/dev/null 2>&1
        echo "$(date '+%m-%d %H:%M') downloaded $2: $(grep -hE '^\[mhqa\]|failed stages' $O/$2/pager_rwkv7_r4$2.log 2>/dev/null | tr '\n' ' ' | cut -c1-500)"; }
push() { r=$(k $1 kernels push -p "$(cygpath -w tools/kaggle/k$1/vssm-pager-r4$2)" 2>&1 | tail -1); echo "$(date '+%m-%d %H:%M') push $2 (account $1): $r"
         echo "$r" | grep -q "successfully pushed"; }
declare -A acc=([mqdev]=1 [mqs1]=1 [mqs2]=2 [mqs3]=2 [mqp1a]=1 [mqp1b]=2)
declare -A pushed done
for j in $PUSHED; do pushed[$j]=1; done      # jobs already pushed by hand (e.g. PUSHED="mqdev mqs1 mqs2 mqs3"); not pushed again
now=$(date +%s); [ "$1" -gt "$now" ] && { echo "$(date '+%m-%d %H:%M') sleeping $(( ($1 - now) / 60 )) min until the quota reset"; sleep $(( $1 - now )); }
size=""
while :; do
  for j in mqdev mqs1 mqs2 mqs3; do
    [ -z "${pushed[$j]}" ] && push ${acc[$j]} $j && pushed[$j]=1
  done
  for j in "${!pushed[@]}"; do
    [ -n "${done[$j]}" ] && continue
    s=$(st ${acc[$j]} $j)
    case "$s" in COMPLETE|ERROR|CANCEL*) echo "$(date '+%m-%d %H:%M') $j $s"; get ${acc[$j]} $j; done[$j]=$s;; esac
  done
  if [ -n "${done[mqdev]}" ] && [ -z "$size" ]; then
    [ "${done[mqdev]}" = COMPLETE ] || { echo "mqdev ended ${done[mqdev]}: P1 not started; needs a decision"; exit 4; }
    size=$(python - <<'EOF'
import json, glob
rows = {}
for f in glob.glob("results/raw/round23/mqdev/screen/pager_rwkv7_out/pager_rwkv7.jsonl"):
    for L in open(f, encoding="utf-8"):
        r = json.loads(L)
        if r.get("event") == "mhqa_row" and r["task"] == "mhqa" and 0 <= r["sample"] < 20:
            rows[r["sample"]] = r
if len(rows) < 20:
    print("INCOMPLETE")
else:
    a2 = sum(r["oprm2k"] for r in rows.values()); a8 = sum(r["oprm8k"] for r in rows.values())
    print(2048 if a2 > a8 else 8192)
EOF
)
    echo "$(date '+%m-%d %H:%M') dev rule -> OPRM size $size"
    [ "$size" = INCOMPLETE ] && { echo "mqdev has fewer than 20 dev rows: P1 not started; needs a decision"; exit 4; }
    R23_SIZE=$size OWNER=justtayyab python tools/kaggle/make_jobs.py mqp1a && R23_SIZE=$size OWNER=muhammadmobeennasir python tools/kaggle/make_jobs.py mqp1b
  fi
  if [ -n "$size" ] && [ -z "${pushed[mqp1a]}" ]; then push 1 mqp1a && pushed[mqp1a]=1; fi
  if [ -n "$size" ] && [ -z "${pushed[mqp1b]}" ] && { [ -n "${done[mqs2]}" ] || [ -n "${done[mqs3]}" ]; }; then push 2 mqp1b && pushed[mqp1b]=1; fi
  [ ${#done[@]} -ge 6 ] && break
  sleep 1200
done
PYTHONIOENCODING=utf-8 python tools/stats/stats_r23.py > $O/stats_r23.txt 2>&1; cat $O/stats_r23.txt
