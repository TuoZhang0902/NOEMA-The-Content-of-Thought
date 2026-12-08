# Four-step grid results and next experiment

We trained all three groups for one epoch on the same 2,000 maps. Training included one version of each puzzle. On the development set, we also tested a matched pair: the instructions and choices stayed the same, but moving one wall changed the correct endpoint.

| Training group | Correct across all four map versions | Original and edited map both correct |
| --- | ---: | ---: |
| A · Final answer only | 95/240 (39.6%) | 4/60 |
| B · Final answer and intermediate images | 95/240 (39.6%) | 2/60 |
| C · Final answer and intermediate positions | 90/240 (37.5%) | 1/60 |

Neither form of intermediate supervision improved accuracy in this run. One training seed and 60 map pairs give us little basis for ranking the methods.

## What we checked

- **The labels matched the maps.** We read the positions and walls from the images and replayed the moves. The training and development answers matched.
- **The choices gave away some information.** A rule that ignored both the map and the moves got 95/240, tying A and B. It picked the candidate with the lowest total Manhattan distance to the other three.
- **C learned familiar routes.** In a separate 32-map experiment using only position supervision, C got all 32 training endpoints right. Moving a wall changed every correct endpoint, yet C gave its old answer on all 32. On new maps it got 3/32 endpoints right.
- **B's image score barely penalized staying still.** In the matching 32-map experiment, repeating the starting image at every step scored better than B on every new map. Most of the picture stays the same when the agent moves one cell.

## Proposed next run

Give A, B and C the same pairs during training so identical instructions can require different answers. For B, score the change in each cell and give extra weight to the cells the agent leaves and enters. On new pairs, check whether C predicts both endpoints correctly and whether B beats repeating the starting image. Keep the original development set for comparison.
