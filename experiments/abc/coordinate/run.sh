#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
repo="$HOME/NOEMA-The-Content-of-Thought"
data="${NOEMA_DATA:-$repo/data/train-v2}"
source "$repo/.venv/bin/activate"
if [[ ! -f "$data/train.jsonl" && -z "${NOEMA_DATA:-}" ]]; then
  for d in "$HOME/train-v2" "$HOME/data/train-v2" "$repo/train-v2"; do
    if [[ -f "$d/train.jsonl" ]]; then data=$d; break; fi
  done
fi
if [[ ! -f "$data/train.jsonl" ]]; then echo "Set NOEMA_DATA to the train-v2 directory"; exit 1; fi
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
mode="${1:-smoke}"
case "$mode" in
  smoke) out=$(mktemp -d);;
  full) out=runs; mkdir -p "$out";;
  *) exit 2;;
esac
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name())'
python preflight.py "$data"
if [[ $mode == smoke ]]; then
  python - "$data" "$out" <<'PY'
import sys,json,shutil
from pathlib import Path
data,out=map(Path,sys.argv[1:])
for split in ('train','val'):
    lines=(data/f'{split}.jsonl').read_text().splitlines()[:4]
    (out/f'{split}.jsonl').write_text('\n'.join(lines)+'\n')
    for line in lines:
        r=json.loads(line)
        for name in [r['image'], *r['frames']]:
            (out/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(data/name,out/name)
PY
  data=$out
fi
for g in A B C; do
  cond=A_answer
  if [[ $g == B ]]; then cond=B_visual; fi
  if [[ $g == C ]]; then cond=C_position; fi
  extra=()
  if [[ $mode == smoke ]]; then
    extra=(--epochs 1 --limit 4)
  else
    extra=(--epochs 5 --limit 2000)
    if [[ $g == B ]]; then extra+=(--visual-cache B-cache.pt); fi
    if [[ -e "$out/$g/last.pt" ]]; then extra+=(--resume); fi
  fi
  python -m src.train --data-dir "$data" --output-dir "$out/$g" --condition "$cond" \
    --variants original --batch-size 1 --grad-accum 4 --learning-rate 1e-4 --lr-schedule cosine \
    --warmup-ratio 0.1 --min-lr 1e-5 --weight-decay 0.01 --rank 8 --alpha 16 \
    --lora-targets q_proj,v_proj --seed 4776 --device cuda --dtype bfloat16 --aux-weight 0.1 \
    --gradient-checkpointing --validate-each-epoch --save-every 50 "${extra[@]}"
  test -s "$out/$g/best.pt"
done
if [[ $mode == smoke ]]; then
  echo "GPU SMOKE PASSED"
  exit 0
fi
python compare.py
tar -czf NOEMA-3-results.tar.gz runs/{A,B,C}/{best.pt,progress.json,run.json,metrics.jsonl} runs/{predictions,summary}.json
echo "DONE $PWD/NOEMA-3-results.tar.gz"
