#!/bin/bash
# usage: bash shapley.sh [--attn ...] [--seed N] [--bi] [--conf 1.0] [--n 20]   (--n limits the number of test words; omit for the full set)
cd "$(dirname "$0")"
ATTN=global; SEED=57; BI=No; CONF=""; N=0
while [ $# -gt 0 ]; do
  case $1 in
    --attn) ATTN=$2; shift 2;;
    --seed) SEED=$2; shift 2;;
    --bi) BI=Yes; shift;;
    --conf) CONF=$2; shift 2;;
    --n) N=$2; shift 2;;
    *) break;;
  esac
done
PAT="logs/Model_check_seed_${SEED}_*_bi_${BI}_*_attn_${ATTN}_dot_D3_esacc${CONF:+_conf$CONF}"
W=$(ls -d $PAT 2>/dev/null | head -1)
[ -f "$W/weights.h5" ] || { echo "no weights.h5 found for these flags ($PAT)"; exit 1; }
echo "model: $W"
TF_CPP_MIN_LOG_LEVEL=3 SUMMARY=Yes SUMMARY_N=$N ATTN=$ATTN BI=$BI SCORE=dot WEIGHTS=$W python seq2seq_viz.py $SEED 2>&1 | grep "SUMMARY\|Error\|Traceback"
