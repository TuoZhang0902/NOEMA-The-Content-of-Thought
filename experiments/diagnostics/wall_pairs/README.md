# Experiment 2 · Does moving a wall change the answer?

2026-12-13 · 120 new four-move families · seed 47761213 · epoch-2 best.pt for A/B/C

Each family keeps start, actions and ordered options fixed. The relevant edit relocates one wall and changes the correct answer. The irrelevant edit relocates a wall without changing any step. The appearance control changes the palette alone. The primary endpoint requires **both original and relevant correct**.

| Counts out of 120 | A | B | C |
| --- | ---: | ---: | ---: |
| Original correct | 69 | 70 | 68 |
| Relevant correct | 51 | 57 | 57 |
| Both correct | 8 | 12 | 9 |
| Changed answer on relevant edit | 14 | 18 | 12 |
| Unchanged on irrelevant edit | 111 | 108 | 111 |
| Original and irrelevant both correct | 65 | 64 | 65 |
| Unchanged on palette change | 104 | 92 | 107 |
| Original and palette both correct | 62 | 54 | 60 |

Predictions usually stayed fixed even when the correct answer changed. Mean softmax probability of the new answer increased by 6.40, 6.73 and 5.73 percentage points respectively. Staying fixed need not mean zero sensitivity. In the raw summaries corrected/newly_broken describe changes in correctness even if the predicted letter stays fixed.

B had 4 more successful pairs than A. The descriptive paired bootstrap interval for B minus A is −2.50 to +9.17 percentage points (5,000 resamples of families). Unadjusted exact McNemar p-values for B/A, C/A and C/B are .424, 1.000 and .581. One training seed, no evidence for a stable ranking or equivalence.

## Design and limitations

The [frozen design](design.json) excludes train-v2 and reserved layouts. Each ordered pair of different correct letters occurs ten times. Each view has 30 answers per letter. All options are open in all views. Exactly one of the two endpoints matches boundary-only movement. The no-wall rule therefore gets 60/120 in each view and 0/120 pairs. Independent uniform guesses give 6.25% expected pair success. Predictions on similar images are correlated, so this is only a reference.

The filter selects a special set of maps. Single-view accuracy is not directly comparable with the original test. The task does not isolate perception from rule application. A correct pair alone cannot establish a reasoning mechanism. The models were evaluated at epoch 2, so this does not test C's later improvement on the position task.

## Reproduce

Use the [local 1B environment and snapshot](../predicted_probe/README.md). Run from the repository root. Use a clean outputs/wall_pairs directory when changing design. The original run used all 36 blocks, local MPS, bfloat16 and batch 8. No retraining.

```sh
python -B -m experiments.diagnostics.wall_pairs.build
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 python -B -m experiments.diagnostics.wall_pairs.infer "$snapshot"
python -B -m experiments.diagnostics.wall_pairs.score
```

The generated manifest must match design.json. Per-family records and images are local under outputs/wall_pairs. All 480 trajectories were independently replayed, images checked against rendering, model hashes matched to 1C, and the first four images had identical single/batch logits for each group. See [results](results.json) for counts, controls and exploratory no-wall comparisons.
