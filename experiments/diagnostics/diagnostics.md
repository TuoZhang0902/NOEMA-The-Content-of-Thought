# NOEMA · Position decoding and wall edits

December 13, 2026 · [Original train-v2 comparison](../core/train-v2-results.md)

We asked two questions. Can a small classifier read the agent’s position from the model? Does the model change its answer when a wall changes the outcome?

| Experiment | Main observation |
| --- | --- |
| [1A · Visual targets](target_probe/README.md) | A linear probe recovered the cell from 98.18% of true image embeddings. |
| [1B · B predictions](predicted_probe/README.md) | A probe fitted to B’s predicted embeddings recovered 24.75%. |
| [1C · Layer 18](slot_probe/README.md) | Current-cell accuracy with a shared probe across steps was 14.63% for A, 16.29% for B and 19.59% for C. Separate probes per step narrowed the gaps. |
| [1D · C over training](epoch_probe/README.md) | C’s own position head improved from 3.50% to 25.25% on validation between epochs 2 and 5. At epoch 5 it got all four steps right on 6 of 200 maps. |
| [2 · Paired wall edits](wall_pairs/README.md) | When moving one wall changed the answer, A solved both versions on 8 of 120 pairs, B on 12 and C on 9. |
| [2B · C at two checkpoints](wall_2b/README.md) | Correct critical positions rose from 10 to 49 of 240. Both final answers were correct on 9 then 11 of 120 pairs. |

The first three experiments hold maps out from each probe. The VLMs trained on these maps. Experiment 2 uses new maps and the original epoch-2 checkpoints. Experiment 2B found no clear improvement in paired wall accuracy at epoch 5 despite better localization. One training seed limits comparisons across methods.

Each linked directory includes commands and aggregate counts. Reproduction requires the original local archive and train-v2 data. The repository excludes weights, feature caches and generated images.
