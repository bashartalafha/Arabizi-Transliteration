#!/bin/bash
cd "$(dirname "$0")"
run() { a=$1; s=$2; ES=Yes MONITOR=val_accuracy ATTN=$a SCORE=dot python seq2seq.py $s > log_esacc_${a}_${s}.txt 2>&1; }
export -f run
for s in 51 53 55 57 59 61 63; do echo "global $s"; echo "localp $s"; done | xargs -P 3 -L 1 bash -c 'run $0 $1'
ES=Yes MONITOR=val_accuracy ATTN=multip SCORE=dot python seq2seq.py 51 > log_esacc_multip_51.txt 2>&1 &
ES=Yes MONITOR=val_accuracy ATTN=localm SCORE=dot python seq2seq.py 51 > log_esacc_localm_51.txt 2>&1 &
BI=Yes ES=Yes MONITOR=val_accuracy ATTN=localp SCORE=dot python seq2seq.py 51 > log_esacc_bi_localp_51.txt 2>&1 &
wait
touch run_esacc.done
