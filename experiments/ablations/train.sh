#!/usr/bin/env bash
# Reproduce the coordinate runs using the patched Experiment 3 source.
set -euo pipefail
root=$(git rev-parse --show-toplevel)
case "${1:-}" in
  C2) model=3B; run=C2-aux05; revision=66285546d2b821cf421d4f5eb2576359d3770cd3 ;;
  C6) model=7B; run=C6-7B-aux05; revision=cc594898137f460bfe9f0759e9844b3ce807cfb5 ;;
  *) echo 'Usage: bash train.sh C2|C6' >&2; exit 2 ;;
esac
cd "$root/weights/coordinate-exp3"
python -m src.train --revision "$revision" --model "Qwen/Qwen2.5-VL-${model}-Instruct" \
  --data-dir "$root/data/train-v2" --output-dir "$root/outputs/$run" \
  --condition C_position --variants original --epochs 5 --limit 2000 \
  --batch-size 1 --grad-accum 4 --learning-rate 1e-4 --lr-schedule cosine \
  --warmup-ratio 0.1 --min-lr 1e-5 --weight-decay 0.01 --rank 8 --alpha 16 \
  --lora-targets q_proj,v_proj --seed 4776 --device cuda --dtype bfloat16 \
  --aux-weight 0.5 --gradient-checkpointing --validate-each-epoch --save-every 50
