# What happens when a wall blocks a move?

A model sees a grid, a starting point and four directions. It has to tell us where it finishes. If a wall blocks a move, the model should count that instruction and stay in place.

In an [earlier experiment](../../ablations/README.md), we trained two versions of the same model. Both practiced predicting the final square and the square reached after each move. We gave the second model more credit for getting those intermediate squares right. Its position predictions improved, but its final answers did not clearly improve. **Did giving more weight to each step help when the model had to stay put?**

## Try one of the 800 pairs

Start at the red ring in row 2, column 3. Follow **down, right, down, right**. Read coordinates as (row, column).

| Original map | One wall moved |
| :---: | :---: |
| ![Open route from the ring at row 2, column 3](examples/collision-47761216-0165-control.png) | ![A wall at row 3, column 4 blocks the first right move](examples/collision-47761216-0165-blocked.png) |
| After the first two moves, you reach **(3, 4)**. | The first right move hits the wall. You stay at **(3, 3)**. |
| You finish at **(4, 5)**. | You finish at **(4, 4)**. |

The model trained with more weight on tracking (C2) answered **(4, 5) on both maps**. This is one example from the [saved predictions](results/C2/predictions.jsonl#L331-L332). The directions, starting point and number of walls stayed the same.

## What we found

We ran both trained models on 800 new pairs, moving one wall in each pair. We checked the model’s position estimate immediately after the same instruction on both maps. For the main comparison we used the 600 pairs where the wall blocked one of the first three moves. We set the last move aside because its destination is also the final answer.

| What we checked | Less weight on tracking (C1) | More weight on tracking (C2) |
| --- | ---: | ---: |
| Correct position when the move succeeded | 9.5% | 45.7% |
| Correct position when the move was blocked | 21.8% | 34.7% |
| Correct final answer on both maps in a pair | 18.0% | 16.3% |

**Tracking improved in both situations. The gain was 23.3 percentage points smaller when a wall blocked the move.** Across all 1,600 images, the two models got 46.75% and 45.56% of the final answers right. That difference is too small to tell whether the extra training emphasis helped or hurt final accuracy.

For these two models, getting better at reporting a position along the way did not reliably translate into getting the destination right. This test leaves open how the model uses its position estimates to choose an answer.

[Report and uncertainty estimates](REPORT.md) · [Results chart](ReasonSpace_Wall.png) · [How to reproduce the experiment](REPRODUCE.md) · [Study design](design.md)

The [map records](data/pairs.jsonl), [C1 predictions](results/C1/predictions.jsonl), [C2 predictions](results/C2/predictions.jsonl) and [score breakdown](results/summary.json) are available directly in this folder. You can recheck every score without a GPU.
