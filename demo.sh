#!/bin/bash
# usage: bash demo.sh [--attn global|localp|multip|localm] [--seed 51..63] [--bi] [--conf 1.0] [--weights FOLDER] [word ...]
cd "$(dirname "$0")"
ATTN=global; SEED=57; BI=No; CONF=""; W=""
while [ $# -gt 0 ]; do
  case $1 in
    --attn) ATTN=$2; shift 2;;
    --seed) SEED=$2; shift 2;;
    --bi) BI=Yes; shift;;
    --conf) CONF=$2; shift 2;;
    --weights) W=$2; shift 2;;
    *) break;;
  esac
done
PAT="logs/Model_check_seed_${SEED}_*_bi_${BI}_*_attn_${ATTN}_dot_D3_esacc${CONF:+_conf$CONF}"
[ -z "$W" ] && W=$(ls -d $PAT 2>/dev/null | head -1)
[ -f "$W/weights.h5" ] || { echo "no weights.h5 found for these flags ($PAT)"; exit 1; }
echo "model: $W"
TF_CPP_MIN_LOG_LEVEL=3 DEMO=Yes ATTN=$ATTN BI=$BI SCORE=dot WEIGHTS=$W python seq2seq_viz.py $SEED "$@" | grep -v '^$'
