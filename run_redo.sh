#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f run_conf.done ]; do sleep 60; done
runr() { a=$1; s=$2; ES=Yes MONITOR=val_accuracy ATTN=$a SCORE=dot python seq2seq.py $s > log_esacc_${a}_${s}.txt 2>&1; }
export -f runr
for s in 51 53 55; do echo "global $s"; echo "localp $s"; done | xargs -P 3 -L 1 bash -c 'runr $0 $1'
touch run_redo.done
