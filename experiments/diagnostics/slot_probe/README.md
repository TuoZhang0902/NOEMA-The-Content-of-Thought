# Experiment 1C · Reading position from layer 18

2026-12-13 · train-v2 · frozen A/B/C best.pt (epoch 2)

On 2,000 training maps, which positions can a linear classifier recover from each model's four causal slots? Each map is held out from its probe, but all models saw all maps in training. No validation or test maps were scored.

| Model | Start | Current | Current, separate probe per step | All four correct, shared probe |
| --- | ---: | ---: | ---: | ---: |
| A | 1,945/8,000 | 1,170/8,000 | 1,981/8,000 | 4/2,000 |
| B | 2,325/8,000 | 1,303/8,000 | 2,093/8,000 | 10/2,000 |
| C | 2,898/8,000 | 1,567/8,000 | 2,123/8,000 | 24/2,000 |

The primary comparison fits one ridge probe per model and label type across steps. C leads A by 4.96 percentage points on current cells. With four separate probes the gap shrinks to 1.78 points, and C leads B by only 0.38 points. The result depends on how the states are read. The repeated starting label is easier to decode under the shared protocol. These observations cannot identify which information drives answers.

C's original head on raw slots recovered 350/8,000 cells (4.375%). An independent replay with src.train.position_targets confirmed the count and CE 3.58669 (uniform CE 3.58352). This is a fixed epoch-2 snapshot. The epoch's online mean CE was 3.646. The separately fitted classifiers use normalized states. C's last checkpoint remains untested.

## Reproduce

Use the [1B local setup](../predicted_probe/README.md), including its cached B blocks and snapshot variable. From the repository root run

```sh
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 python -B -m experiments.diagnostics.slot_probe.extract "$snapshot"
python -B -m experiments.diagnostics.slot_probe.score
```

The shared extractor restores each checkpoint and retains the first 18 decoder layers. A and C save raw slots under outputs/1c in 40-map blocks. All runs used local MPS, bfloat16 backbone and batch 8. Both first-map single/batch checks passed. The scorer verifies checkpoint hashes, manifest and family order, then reuses the [1B decoder](../predicted_probe/score.py) with five map folds and seed 4776. B counts match 1B. The B comparison here uses hidden states before visual projection.

[Results](results.json) include shuffled trajectories, ridge sensitivity and steps where ignoring walls changes the cell. Paired differences in percentage points give estimate and 2.5/97.5 percentiles from 5,000 map bootstrap samples of fixed predictions. These descriptive intervals omit training-seed and probe-refit variation.
