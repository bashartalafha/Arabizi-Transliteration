#!/bin/bash
cd "$(dirname "$0")"
while [ ! -f run_es.done ]; do sleep 60; done
ES=Yes ATTN=multip SCORE=dot python seq2seq.py 51 > log_es_multip_51.txt 2>&1 &
ES=Yes ATTN=localm SCORE=dot python seq2seq.py 51 > log_es_localm_51.txt 2>&1 &
BI=Yes ES=Yes ATTN=localp SCORE=dot python seq2seq.py 51 > log_es_bi_localp_51.txt 2>&1 &
wait
touch run_es2.done
