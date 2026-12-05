#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f run_esacc.done ]; do sleep 60; done
runc() { l=$1; s=$2; CONF=$l ES=Yes MONITOR=val_accuracy ATTN=global SCORE=dot python seq2seq.py $s > log_conf_${l}_${s}.txt 2>&1; }
export -f runc
{ for s in 51 53 55 57 59 61 63; do echo "1 $s"; done; for s in 51 53 55; do echo "0.5 $s"; echo "2 $s"; done; } | xargs -P 3 -L 1 bash -c 'runc $0 $1'
touch run_conf.done
