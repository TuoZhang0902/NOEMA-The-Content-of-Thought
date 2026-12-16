# NOEMA research progress

December 14, 2026 · Experiments 1A–3 complete

**Does supervising intermediate states help a vision-language model follow a sequence of moves?** We expected step-by-step supervision to help the model keep track of the agent when walls block a move. So far, position prediction has improved more clearly than final answers. In our most direct comparison, C improved from 10 to 49 correct positions out of 240 at the first step affected by a wall edit. It solved both versions of only 9, then 11, of 120 map pairs.

[Original results](core/train-v2-results.md) · [Diagnostic index](diagnostics/diagnostics.md) · [Latest completed comparison](core/coordinate/RESULTS.md)

## The original comparison

Each example starts with a 6 × 6 grid, four ordered moves and four possible endpoints. A move into a wall or beyond the grid consumes a step and leaves the agent in place. Walls stay fixed throughout a trajectory. All three models see the initial image and the same instructions. Four learned slots, one after each move, give us a place to supervise intermediate states during training.

| Model | Training targets | Original test accuracy |
| --- | --- | ---: |
| A | Final answer only | 159/200 (79.5%) |
| B | Final answer and a pooled visual embedding after each move | 151/200 (75.5%) |
| C | Final answer and the agent’s cell after each move | 154/200 (77.0%) |

We trained Qwen2.5-VL-3B-Instruct with LoRA on 2,000 maps for five epochs. The lowest validation answer loss on 200 separate maps selected epoch 2 for all three. A had the highest observed test accuracy. With one seed and 200 shared test maps, the [paired comparisons](core/train-v2-results.md) establish neither a reliable ranking nor equivalence.

## Why we questioned the multiple-choice score

Consider a solver that knows the start and obeys grid boundaries but ignores every wall. On the original test set, its endpoint is correct on **100 of 200** maps. If it picks the closest offered cell by Manhattan distance, breaking ties uniformly, its expected score rises to **83.54%**. We reproduced this calculation using the recorded start, actions and choices in train-v2.

The choices can reward an approximate endpoint even when the simulated trajectory is wrong. That makes the original score difficult to interpret. We still do not know whether the models use this particular shortcut. We therefore checked what information their intermediate states contain and how their answers respond to a controlled wall edit.

## Can we recover the agent’s position?

| Experiment | Main finding | Interpretation |
| --- | --- | --- |
| [1A · Visual targets](diagnostics/target_probe/README.md) | A linear classifier decoded 98.18% of the 8,000 post-move cells from the target embeddings. | Pooling retained substantial position information on these grids. |
| [1B · B’s predictions](diagnostics/predicted_probe/README.md) | The classifier trained on true targets scored 5.23% on B’s predictions. Refitting it on predictions raised accuracy to 24.75%. | B’s predicted vectors carry some position information, but the same classifier transfers poorly. |
| [1C · Layer 18](diagnostics/slot_probe/README.md) | A shared classifier decoded current cells at 14.63% for A, 16.29% for B and 19.59% for C. Separate classifiers per step narrowed the gaps. | The apparent advantage depends partly on how we read the slots. |
| [1D · Checkpoint timing](diagnostics/epoch_probe/README.md) | C’s own position head improved from 28/800 to 202/800 validation positions between epochs 2 and 5. At epoch 5 it tracked all four steps correctly on 6/200 maps. | The selected checkpoint preceded much of the localization gain. This motivated a direct comparison on wall edits. |

In 1A–1C, each classifier was evaluated on maps held out from its own fitting procedure. The underlying models had trained on those maps. Decoding a cell from a representation does not show that the final answer depends on that cell.

## Does the answer change when the wall matters?

[Experiment 2](diagnostics/wall_pairs/README.md) used 120 new map families. Each family held the start, actions and choices fixed across four independently presented images. Moving one relevant wall changed the correct endpoint. Moving an irrelevant wall preserved the trajectory. A palette change preserved the entire layout.

The primary score counts families where the model gets **both the original and the relevant edit correct**. An answer that never changes cannot score a pair. A solved 8/120, B solved 12/120 and C solved 9/120. The small differences do not establish a winner.

[Experiment 2B](diagnostics/wall_2b/README.md) compared C at two checkpoints on the same GPU. The critical step is the first move where the two true trajectories diverge.

| Measure | Epoch 2 | Epoch 5 |
| --- | ---: | ---: |
| Correct critical positions, counting each view separately | 10/240 | 49/240 |
| Both critical positions correct | 1/120 | 4/120 |
| Both final answers correct | 9/120 | 11/120 |
| Answer changed after a relevant edit | 16/120 | 19/120 |
| Answer changed after an irrelevant edit | 8/120 | 18/120 |
| Answer changed after a palette change | 11/120 | 21/120 |

Epoch 5 solved seven previously missed pairs and lost five previously solved pairs. The net gain was 1.67 percentage points (paired 95% bootstrap interval −4.17 to +7.50, exact McNemar p = .774). Answer changes also increased under both controls. We found no clear evidence that better localization translated into more selective responses to walls. Longer training changes multiple components, so this comparison cannot isolate the effect of position supervision. Epoch 2 remains the selected checkpoint.

## Experiment 3 · Does the answer format change the benefit of supervision?

**Completed December 14, 2026.** We rescored the original multiple-choice models and three new coordinate models on the same 120 fresh families. Each success requires solving both the original map and a wall edit that changes the endpoint.

| Answer format | A · Endpoint | B · Visual features | C · Positions |
|---|---:|---:|---:|
| Multiple choice | 13/120 | 14/120 | 12/120 |
| Row and column | 20/120 | 23/120 | 19/120 |

C trailed A by one pair in both formats. The primary interaction was 0 percentage points (95% interval −10 to +10). B led A by three coordinate pairs, with an interval spanning zero. Removing choices did not reveal a clear extra benefit from intermediate supervision in this run.

All three coordinate models solved more pairs but also changed answers more often under recoloring. C switched on 38 of 120 palette edits versus 18 with multiple choice. We still need to explain when recoverable position information influences the final answer. The comparison changes the output space and loss together and covers one seed and four moves.

[Full results, controls and checkpoint instructions](core/coordinate/RESULTS.md)
