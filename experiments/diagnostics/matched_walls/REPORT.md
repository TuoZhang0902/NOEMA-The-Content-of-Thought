# How much does position supervision help when a wall blocks a move?

In the [original validation study](../../ablations/README.md), increasing the position loss weight from 0.1 to 0.5 improved position predictions across all four steps from 215/800 to 414/800, while final answers went from 108/200 to 99/200. We tested whether those gains depend on whether a move succeeds.

We evaluated the same two epoch-five Qwen2.5-VL-3B checkpoints on 800 new pairs of six-by-six grids. Both maps in a pair had the same start, four instructions and number of walls. On one map every move succeeded. On the other, we moved a single wall onto the path so that exactly one move left the agent in place. Each step was blocked in 200 pairs. The models received the image and instructions and predicted row and column directly.

[Plain-language overview and example](README.md) · [Design](design.md) · [Full results](results/summary.json)

## Main finding

We compared each model’s position prediction immediately after the designated move on both maps. The primary analysis used the 600 pairs with a change at steps 1–3. Both possible endpoints remained open on both maps. Stronger supervision improved position accuracy by **36.2 percentage points on free moves and 12.8 points on blocked moves**. The difference in gains was **−23.3 points** for blocked minus free moves (95% paired bootstrap interval −30.2 to −16.5).

| Outcome on the same 600 pairs | C1, weight 0.1 | C2, weight 0.5 | Change in points [95% CI] |
| --- | ---: | ---: | ---: |
| Position after a free move | 57/600 (9.5%) | 274/600 (45.7%) | +36.2 [32.3, 40.2] |
| Position after a blocked move | 131/600 (21.8%) | 208/600 (34.7%) | +12.8 [8.3, 17.5] |
| Final coordinate on free paths | 367/600 (61.2%) | 355/600 (59.2%) | −2.0 [−5.5, 1.7] |
| Final coordinate on blocked paths | 211/600 (35.2%) | 205/600 (34.2%) | −1.0 [−4.2, 2.2] |
| Both final coordinates correct | 108/600 (18.0%) | 98/600 (16.3%) | −1.7 [−4.7, 1.3] |

![Accuracy on the 600 pairs with the edited move at steps one to three](ReasonSpace_Wall.png)

The first move contributed most to the gap. C1 already identified the position after a blocked first move in 90/200 cases, compared with 91/200 for C2. On the matched free move, the count rose from 36 to 126. At steps two and three, blocked-move accuracy improved by 28.5 and 9.5 points. The pooled result therefore does not imply that supervision fails at every collision.

## Final answers and limits

The model with stronger supervision predicted the intermediate position correctly on both maps in 58/600 pairs, up from 17/600. This improvement did not carry over to both final answers. Across all 1,600 images, final accuracy went from 748/1,600 (46.75%) to 729/1,600 (45.56%). The difference was −1.19 points (95% interval −3.19 to +0.88), leaving the direction of the effect uncertain.

We kept step four separate because the edited wall occupies the original endpoint. In those 200 pairs, position gains were 15.5 points on free moves and 11.0 on blocked moves. The difference was −4.5 points (95% interval −12.5 to +3.5).

These results locate a gap between position tracking and final answers for two fixed checkpoints. Each model used its own trained position head. The experiment cannot establish whether the final decoder uses that information or why it sometimes fails. Intervals come from 10,000 resamples of whole pairs within step and cover map variation for one training seed. The controlled maps have at most one collision and no boundary hits. Their absolute accuracies are specific to this design.
