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

## Matched wall experiment

[One wall, two routes](matched_walls/README.md) compares the two epoch-five 3B coordinate models on 800 new map pairs. On the 600 pairs edited before the last step, the gain in position accuracy was 23.3 percentage points smaller when a wall blocked the move. The [report](matched_walls/REPORT.md) separates position predictions from final answers.

## Coordinate C position check

[diagnose_positions.py](diagnose_positions.py) compares the selected Experiment 3 C checkpoint's native position head with its greedy two-digit answer on the original train-v2 validation split. This is an exploratory diagnostic. The validation set was used for checkpoint selection. It does not measure causal dependence on slots or provide a fresh test score.

Use the [Experiment 3 release](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/tag/noema-exp3). From the repository root, with both archives in the current directory and a fresh outputs/position-bundle directory, run

```sh
sha256sum -c experiments/core/coordinate/SHA256SUMS
mkdir -p outputs/position-bundle
tar -xzf NOEMA-3.tar.gz -C outputs/position-bundle
tar -xzf NOEMA-3-results.tar.gz -C outputs/position-bundle/NOEMA-3
python experiments/diagnostics/diagnose_positions.py --bundle outputs/position-bundle/NOEMA-3 --device cuda
```

If both archives are already extracted together, pass the existing NOEMA-3 directory directly. The script loads the patched release source and runs/C/best.pt. Use the original training environment with the pinned Qwen backbone available. The default data directory is data/train-v2. Add --check-only to verify checkpoint metadata and validation fingerprints without loading the backbone. Batch size defaults to one to match the release validation run.

The script writes summary.json and predictions.jsonl under outputs/coordinate-C-positions. Choose a new --output-dir for another run. Check matches_reference against the saved 101/200 final validation answers before interpreting results. Each record contains one-based gold and predicted coordinates, per-step move types and the final answer. Column decoding uses the model's predicted row. No labels enter the prompt.

- per_step reports each step separately. all_positions pools 800 positions and all_four counts complete trajectories across 200 maps.
- fourth_step_vs_answer compares the direct endpoint from the position head with the generated coordinate. head_only counts a correct endpoint with a wrong answer. answer_only counts the reverse.
- all_four_vs_answer uses the stricter requirement that the position head gets every step correct.
- by_move separates successful moves, wall collisions and boundary stops according to the true trajectory.
