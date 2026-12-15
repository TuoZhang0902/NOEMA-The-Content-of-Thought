# Coordinate prediction and intermediate states

These exploratory runs use original four-move maps from train-v2. The 200 validation maps are shared across conditions. Each map contributes four position predictions and one final coordinate. The training diagnostic uses a separate sample of 200 training maps. All runs use one training seed (4776).

| Run | Model | Position weight | Epoch | Positions correct / 800 | All four / 200 | Final / 200 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [C0](results/coordinate-C-positions/summary.json) | 3B | 0.1 | 3 | 137 | 4 | 101 |
| [C1](results/coordinate-C-epoch5/summary.json) | 3B | 0.1 | 5 | 215 | 7 | 108 |
| [C2](results/C2-epoch5-positions/summary.json) | 3B | 0.5 | 5 | 414 | 26 | 99 |
| [C6](results/C6-epoch5-positions/summary.json) | 7B | 0.5 | 5 | 462 | 46 | 106 |

The [training subset](results/coordinate-C-train200/summary.json) yielded 128/800 positions and 109/200 final answers at epoch 3. C0 uses the minimum validation loss checkpoint. C1, C2 and C6 compare the same training duration. C6 also changes the width, number of trainable parameters and decoder depth. We did not evaluate 7B at weight 0.1.

## C4 paired analysis

At epoch 5, stronger 3B supervision improved the number of correctly predicted positions on 129 maps. Among those maps 4 answers became correct and 13 became incorrect. Across all maps the counts were 11 and 20 (two-sided exact McNemar p = 0.149613). The observed decline in answer accuracy is inconclusive. The [paired results](results/C4-analysis/summary.json) also separate steps 1–3 to exclude the endpoint.

## C7 inference interventions

We replaced hidden states at the first three action slots with states from a different map at the same step. A separate run swapped the preceding whitespace positions using the same donors. Both digit passes received the intervention. The fourth slot was untouched.

| Model | Block | Baseline | Slot swap | Whitespace swap | Answers changed, slots / whitespace |
| --- | ---: | ---: | ---: | ---: | ---: |
| [3B](results/C7-3B/summary.json) | 18 | 49.5% | 49% | 50% | 34 / 6 |
| [7B](results/C7-7B/summary.json) | 14 | 53% | 54.5% | 44% | 10 / 46 |

Prediction sensitivity differed across models and positions. Whitespace states can carry instruction context. One donor assignment per model cannot isolate the effect of spatial information or establish a general scaling trend.

## Reproduction

Run from the repository root. Check the committed predictions with Python 3.11 and its standard library.

```bash
python3 experiments/ablations/verify.py
```

The following GPU commands require the [Experiment 3 coordinate source and results](../core/coordinate/RESULTS.md#reuse) under `weights/coordinate-exp3`, the fixed dataset under `data/train-v2`, and fresh output paths. See [C2](results/C2-aux05/run.json) and [C6](results/C6-7B-aux05/run.json) for recorded revisions and package versions. The published data paths are relative. The scripts reconstruct the original terminal commands. C7 is the script used on the VM.

```bash
a=experiments/ablations
d=experiments/diagnostics
python "$a/diagnose_training.py"
python "$d/diagnose_positions.py" --bundle weights/coordinate-exp3 --device cuda
for run in C2 C6; do
  bash "$a/train.sh" "$run"
  python "$a/extract_checkpoint.py" "$run"
  python "$d/diagnose_positions.py" --bundle "weights/$run-epoch5" --device cuda --output-dir "outputs/$run-epoch5-positions"
done
python "$d/c7_intervention.py" --bundle weights/C2-epoch5 --output outputs/C7-3B
python "$d/c7_intervention.py" --bundle weights/C6-epoch5 --output outputs/C7-7B
```

C1 requires the separately supplied 3B epoch 5 coordinate checkpoint. Place it at `weights/coordinate-epoch5/runs/C/best.pt` and copy the patched `src` from the Experiment 3 bundle to `weights/coordinate-epoch5/src`. The filename follows the diagnostic loader convention. The original minimum-loss checkpoint remains in the Experiment 3 bundle. C4 can also be verified directly from the committed results without these weights.

```bash
python experiments/diagnostics/diagnose_positions.py --bundle weights/coordinate-epoch5 --device cuda --output-dir outputs/coordinate-C-epoch5
python experiments/ablations/relationship.py
```

Raw logs, datasets, optimizer states and model weights stay outside Git. Checkpoint hashes are recorded in the validation summaries. Run verification against the committed snapshot before comparing new runs.
