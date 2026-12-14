# Experiment 2B · Does improved localization help with wall edits?

December 13, 2026 · C, one training seed, exploratory checkpoint comparison. Epoch 2 remains selected. Both checkpoints ran on the same L4 with BF16, all 36 layers and batch 8. No retraining.

We compared each of 120 original maps with a version where one wall changes the answer. Two other versions change an irrelevant wall or the palette while keeping the answer fixed. The critical step is the first time the two true trajectories differ. This occurs on steps 1–4 in 55, 25, 40 and 0 families respectively.

| Measure | Epoch 2 | Epoch 5 |
| --- | ---: | ---: |
| Correct position across four steps and four views | 67/1920 | 393/1920 |
| Correct critical position on original and relevant views, counted separately | 10/240 | 49/240 |
| Both critical positions correct | 1/120 | 4/120 |
| Both final answers correct (primary) | 9/120 | 11/120 |
| Both critical positions and both final answers correct | 1/120 | 1/120 |
| Answer changes after relevant / irrelevant / palette edits | 16 / 8 / 11 | 19 / 18 / 21 |
| Mean rise in probability of the new correct answer after relevant edit | 5.53 pp | 7.04 pp |

The native position head improved, but all four epoch-5 critical pair successes were at step 1. Final pair success gained seven families and lost five (+1.67 percentage points, paired 95% bootstrap interval −4.17 to +7.50, two-sided exact McNemar p=.774). The change in probability gain was +1.51 points (interval −2.63 to +5.83). Control switches also increased. These data do not establish more selective wall use or a causal effect of supervision. Longer training changes multiple model components.

Archived epoch-2 MPS predictions differed from CUDA on 12/480 views. Both devices solved nine pairs, with two gained and two lost. Use CUDA for both sides of the comparison. Single versus batch logits differed on the first view at both epochs, with matching answer and position argmaxes.

## Reproduce scoring

From the repository root, run the following with Python 3.11+ and NumPy. Keep the private VM archive at outputs/wall_2b/NOEMA-2B-results.tar.gz and the original pairs.jsonl and C blocks under outputs/wall_pairs/. The scorer reads the archive in memory and checks batch metadata, hashes against the frozen references, view order and value ranges.

```sh
python -B -m experiments.diagnostics.wall_2b.score > /tmp/noema-2b.json
diff -u experiments/diagnostics/wall_2b/results.json /tmp/noema-2b.json
```

[Full results](results.json) use 10,000 paired family resamples with seed 47761213. Secondary tests are unadjusted. View order is original, relevant, irrelevant, appearance. Position class IDs follow src/coords.py. Independent Python counts matched the primary, position and switch totals.

## Reproduce inference

Use the [1B setup](../predicted_probe/README.md) with the original archive, train-v2, and the pinned Qwen snapshot under outputs/1b/direct. Recreate the [Experiment 2 inputs and archived C predictions](../wall_pairs/README.md) before scoring. The recorded GPU run used PyTorch 2.6.0+cu124. Start with an empty outputs/wall_2b/cuda directory. To keep the downloaded archive intact, run these commands in a separate checkout.

```sh
python -B -m experiments.diagnostics.wall_2b.infer cuda
tar -czf outputs/wall_2b/NOEMA-2B-results.tar.gz outputs/wall_2b/cuda
```

The archive digest in results.json identifies the original download. Repacking changes this digest even when predictions match.
