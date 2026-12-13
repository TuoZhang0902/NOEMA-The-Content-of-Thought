# A · Final-answer supervision on train-v2

This baseline uses only the final answer as the training target. The model saw 2,000 original training examples and was scored on 200 validation examples after each epoch. No test or paired-intervention scores are reported.

| Epoch | Updates | Train accuracy | Validation accuracy | Train loss | Validation loss |
|---:|---:|---:|---:|---:|---:|
| 1 | 500 | 72.80% | 67.0% | 0.6472 | 0.7620 |
| 2 | 1,000 | 84.55% | 79.5% | 0.4098 | 0.6479 |
| 3 | 1,500 | 89.55% | 79.0% | 0.2983 | 0.6810 |
| 4 | 2,000 | 92.55% | 80.0% | 0.2669 | 0.8361 |
| 5 | 2,500 | 95.50% | 80.0% | 0.2094 | 1.0352 |

The minimum validation loss selects epoch 2 (159/200 correct). Epochs 4 and 5 each scored one more correct answer, while validation loss increased. This pattern suggests overfitting after epoch 2.

## Reproduction

Source commit `afc3db1cc173fe676862938864a19229c2dca3da` on an NVIDIA L4. See `run.json` for the model revision, dataset fingerprints and dependencies. The data directory is recorded relative to the repository. Runtime and peak GPU memory were not recorded here.

```bash
python -u -m src.train --data-dir data/train-v2 --output-dir outputs/A_n2000_e5_cosine \
  --condition A_answer --variants original --limit 2000 --epochs 5 \
  --batch-size 1 --grad-accum 4 --learning-rate 1e-4 --lr-schedule cosine \
  --warmup-ratio 0.1 --min-lr 1e-5 --weight-decay 0.01 --rank 8 --alpha 16 \
  --lora-targets q_proj,v_proj --seed 4776 --device cuda --dtype bfloat16 \
  --gradient-checkpointing --validate-each-epoch --save-every 50
```

The original VM run stored checkpoints in `experiments/A_n2000_e5_cosine/`. Use the explicit `best.pt` path for evaluation. The directory defaults to `last.pt`. See `progress.json` for epoch metrics and `metrics.json` for final training scores.
