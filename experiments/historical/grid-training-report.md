# Four-step grid results, round 1

We trained all three groups for one epoch on the same 2,000 maps. Training included one version of each puzzle. On the development set, we also tested a matched pair: the instructions and choices stayed the same, but moving one wall changed the correct endpoint.

| Training group | Correct across all four map versions | Original and edited map both correct |
| --- | ---: | ---: |
| A · Final answer only | 95/240 (39.6%) | 4/60 |
| B · Final answer and intermediate images | 95/240 (39.6%) | 2/60 |
| C · Final answer and intermediate positions | 90/240 (37.5%) | 1/60 |

B and C both scored below A on the paired measure. With one training seed and 60 families, we cannot reliably rank the three training objectives.

## What we checked

- **The labels matched the maps.** We read the positions and walls from the images and replayed the moves. The training and development answers matched.
- **The choices gave away some information.** A rule that ignored both the map and the moves got 95/240, tying A and B. It picked the candidate with the lowest total Manhattan distance to the other three. Across the 240 examples, A chose the same candidate as this rule 95 times and B chose it 98 times. Matching the rule’s accuracy leaves open how each model made its choices.
- **The position head fit the 32 training endpoints.** In a separate 32-map experiment using only position supervision, C got all 32 training endpoints right. Moving a wall changed every correct endpoint, yet C gave its old answer on all 32. On new maps it got 3/32 endpoints right.
- **Repeating the initial image gave a strong visual baseline.** In the matching 32-map experiment, repeating the starting image at every step scored better than B on every new map. Most of the picture stays the same when the agent moves one cell.

## Follow-up with paired training maps

In round 2, all three groups trained on 128 original and edited map pairs for four epochs. B learned changes in visual features relative to the starting frame, with extra weight on the starting and current cells. On 64 new families, A, B and C got both endpoints right on 2, 0 and 2 pairs, respectively. The two-round report also gives scores on the original development set. [Two-round results](grid-training-results/README.md)
