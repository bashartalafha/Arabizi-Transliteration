#!/bin/bash
cd "$(dirname "$0")"
run() { a=$1; s=$2; ES=Yes ATTN=$a SCORE=dot python seq2seq.py $s > log_es_${a}_${s}.txt 2>&1; }
export -f run
for s in 51 53 55 57 59 61 63; do echo "global $s"; echo "localp $s"; done | xargs -P 3 -L 1 bash -c 'run $0 $1'
touch run_es.done
