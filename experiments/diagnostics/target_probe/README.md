# Can we read the agent's cell from B's visual targets?

2026-12-13 · Local CPU · train-v2

The frozen image encoder's pooled targets preserve position on this grid style. A linear probe decoded **7,854 of 8,000 cells (98.18%)**. This measures information in the training targets. It leaves open whether B predicts or uses that information.

## Reproduce

Run from the repository root with Python 3.10+ and PyTorch (tested with 2.10.0). Keep the original archive at `~/Downloads/NOEMA_ABC_final.tar.gz` and manifest at `data/train-v2/train.jsonl`.

```sh
python3 -B experiments/diagnostics/target_probe/probe.py
```

The script reads B's visual-targets.pt in memory, checks the manifest hash against run.json, verifies distinct families and layouts, and checks consecutive repeated positions against identical cached vectors. The original validation and test splits stay unused.

## Method

Use five folds of 400 maps each, seed 4776. Train on 1,600 maps per fold. Keep all four frames together. Each prediction sees only one unit-normalized 2,048-dimensional vector. The label is the post-move cell among 36 possibilities. Fit ridge regression to one-hot labels with a free intercept, using the training mean to center features. Set the ridge penalty to the mean diagonal of the centered training Gram matrix XᵀX. Pick the largest score. No parameter search.

## Checks

| Measure | Correct / total | Accuracy |
| --- | ---: | ---: |
| All post-move frames | 7,854 / 8,000 | 98.18% |
| Count each distinct cell once per map | 5,103 / 5,196 | 98.21% |
| All four positions correct on a map | 1,908 / 2,000 | 95.40% |
| Both ends correct when the agent moved between cached frames | 3,759 / 3,897 | 96.46% |
| Shuffle whole training trajectories across maps | 217 / 8,000 | 2.71% |
| Always guess the training fold's most frequent cell | 173 / 8,000 | 2.16% |
| Uniform guess, expected | 1 / 36 | 2.78% |

Fold accuracy ranged from 97.69% to 98.94%. Resampling maps 5,000 times gives a descriptive 95% interval of 97.76–98.58% conditional on the fitted predictions. This excludes variation from retraining. See [raw counts](results.json).

Each target comes from a rendered image already showing the correct position. Decoding four images independently does not demonstrate sequential reasoning. A low cosine loss can coexist with poor reconstruction of small position differences. A future test could compare decoded positions from B's predictions and true targets on fresh maps.
