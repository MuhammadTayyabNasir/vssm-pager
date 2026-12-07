#!/bin/bash
# Mirror everything on the Kaggle account justtayyab into vssm_pager/kaggle_mirror/:
#   kernels/<name>/source/  (kaggle kernels pull -m: the script as last pushed + kernel-metadata.json)
#   kernels/<name>/output/  (kaggle kernels output: every output file of the latest version, no filter)
#   datasets/<name>/        (kaggle datasets download --unzip)
# Kaggle's CLI only serves the latest version of a kernel's output; earlier versions' outputs were
# downloaded when they ran (see DATA.md).
cd /c/Users/dell/Downloads/research_paper/vssm_pager
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
K=~/.local/bin/kaggle.exe
M=archive/kaggle_mirror_justtayyab
mkdir -p $M/kernels $M/datasets
$K kernels list --mine --page-size 100 --csv 2>/dev/null | tail -n +2 | cut -d, -f1 > $M/kernels_list.txt
$K datasets list --mine --csv 2>/dev/null | tail -n +2 | cut -d, -f1 > $M/datasets_list.txt
while read ref; do
  [ -z "$ref" ] && continue
  n=${ref#*/}
  mkdir -p $M/kernels/$n/source $M/kernels/$n/output
  $K kernels pull "$ref" -p $M/kernels/$n/source -m > $M/kernels/$n/pull.txt 2>&1 || echo "pull failed: $ref"
  $K kernels status "$ref" > $M/kernels/$n/status.txt 2>&1
  for try in 1 2 3; do
    $K kernels output "$ref" -p $M/kernels/$n/output -o > $M/kernels/$n/output.txt 2>&1 && break
    sleep 10
  done
  echo "$(date +%T) $n: $(ls -1 $M/kernels/$n/output | wc -l) output files, $(du -sh $M/kernels/$n/output | cut -f1)"
done < $M/kernels_list.txt
while read ref; do
  [ -z "$ref" ] && continue
  n=${ref#*/}
  mkdir -p $M/datasets/$n
  $K datasets download "$ref" -p $M/datasets/$n --unzip > $M/datasets/$n/download.txt 2>&1
  $K datasets metadata "$ref" -p $M/datasets/$n >> $M/datasets/$n/download.txt 2>&1
  echo "$(date +%T) dataset $n: $(ls -1 $M/datasets/$n | wc -l) files"
done < $M/datasets_list.txt
find $M -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
echo "TOTAL: $(du -sh $M | cut -f1)"
echo ALLDONE
