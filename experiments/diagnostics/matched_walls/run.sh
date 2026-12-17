#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
echo '1120f1a40bc9f878898fb2b3f47afac29f15b6951623b1a820f4d3f06e5b9655  data/pairs.jsonl' | sha256sum -c -
mkdir -p outputs
run_model() {
  python -u controlled_infer.py --bundle NOEMA-3 --manifest data/pairs.jsonl \
    --output "outputs/$1" --checkpoint "weights/$2-epoch5/runs/C/best.pt" \
    --expected-weight "$3" --expected-sha256 "$4" --expected-epoch 5 --batch-size 8 --resume
}
run_model C1 coordinate 0.1 dd32b645d626c7c7d2020094657a8a7e9476daeb55428f74d6fbeabbab563616
run_model C2 C2 0.5 ed81cc2ad41bac46f34123eeafe43a669e82ee172a82cb236c11d17370efd757
python controlled_analysis.py --manifest data/pairs.jsonl \
  --predictions C1=outputs/C1/predictions.jsonl C2=outputs/C2/predictions.jsonl \
  --compare C1 C2 --output outputs/summary.json
