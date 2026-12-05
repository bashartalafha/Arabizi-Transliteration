#!/bin/bash
cd "$(dirname "$0")"
while [ -z "$(ls logs/*seed_57*attn_global_dot_D3_esacc/weights.h5 2>/dev/null)" ]; do sleep 30; done
bash demo.sh tamam kefak 7elo > test_demo.txt 2>&1
bash shapley.sh --seed 57 --n 20 > test_shapley.txt 2>&1
while [ ! -f run_redo.done ]; do sleep 60; done
for m in "--attn global" "--attn localp" "--attn multip" "--attn localm" "--bi --attn localp" "--conf 1.0 --attn global"; do
  bash shapley.sh --seed 51 $m > "log_shapley_$(echo $m | tr -d ' -').txt" 2>&1
done
touch run_after.done
