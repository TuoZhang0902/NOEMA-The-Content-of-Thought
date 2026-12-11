# Four-step grid training results

We compared two ways to supervise the four intermediate steps of a grid puzzle. B predicts visual features after each move. C predicts the agent’s cell after each move. Both also train on the final answer. A trains on the final answer alone. At evaluation, all three see the same initial map, four moves and four possible endpoints.

For each evaluation family we scored the original map and three variants separately. One wall edit changes the endpoint, a second wall edit preserves the route, and the last variant changes only the appearance. The paired scores below use the original map and the edit that changes the endpoint. They share the start, moves and ordered choices. A pair counts as correct only if the model gets both endpoints right.

| Training group | First run, original development pairs | Second run, new pairs | Second run, original development pairs |
| --- | ---: | ---: | ---: |
| A, final answer | 4/60 | 2/64 | 1/60 |
| B, visual supervision | 2/60 | 0/64 | 0/60 |
| C, position supervision | 1/60 | 2/64 | 1/60 |

In round 1, each group trained on the same 2,000 original maps for one epoch. A and B each answered 95 of the 240 development views correctly, as did a rule that used only the four candidate coordinates. Their equal totals masked different choices on individual examples. [Round 1 diagnostics](../grid-training-report.md)

In round 2, each group started again from the same pretrained model and trained on 128 pairs (256 examples) for four epochs. B predicted each cell’s change in visual features from the starting frame, with extra weight on the starting and current cells. On the 256 new held-out views, A, B and C answered 117, 107 and 108 correctly. On the 64 pairs where the wall edit changed the correct endpoint, C kept its answer on 61 pairs. Its position head correctly identified the agent’s cell on 93 of the 1,024 individual steps across all four views.

Each round used one shared training seed across groups (4776 in round 1 and 120789 in round 2). Neither B nor C exceeded A on the paired measure in either round. C’s low position accuracy limits what the answer scores can tell us about how the model used position information. To test the causal contribution of the intermediate slots, a separate experiment could swap their states between paired maps within a fixed model and compare the resulting answers with a same-map control.

## Reviewing the answer-only baseline

On the original development set, round 1 A scored 32/60 on one-step original maps and 116/240 across all one-step views. On four-step maps it scored 23/60 on originals and 95/240 across all views. Round 2 A scored 117/256 across the new four-step held-out views. Even on its own training pairs it answered 123/256 views correctly and got both endpoints right on 3/128 pairs. The [Task A run guide](../../../src/reasonspace/README.md) shows how to inspect the model, load the archived checkpoint, repeat training, and score each horizon separately.

## Saved files

[Download the complete training archive from the GitHub release](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/download/grid-training-2026-12-07/all-experiments.tar).

- `results-summary.json` records the second run's final metrics. The official four-step development set and the new held-out set are reported separately.
- The [model and training modules](../../../src/reasonspace/) cover both rounds. The [paired runner](../../../src/reasonspace/paired/v2_pilot.py), [map generator](../../../src/reasonspace/paired/v2_data.py) and [preflight checks](../../../src/reasonspace/paired/preflight.py) implement the second round. The old script paths in this results directory forward to those modules. The release preserves the original scripts and launcher.
- `all-experiments.tar` holds the first-round pilot and full checkpoints, intermediate diagnostic checkpoints, and second-round checkpoints for all three groups. It also includes predictions, scores, generated maps and labels, and training code. The pretrained base model is obtained separately.

The full archive is 283,064,320 bytes. Its SHA-256 is `a85ed66a69bbd4420f23be89db13b930e7f7db9c8ffbb0b00cec4547e41709b3`. To unpack and verify its contents, run:

```sh
mkdir grid-results
tar -xf all-experiments.tar -C grid-results
cd grid-results
shasum -a 256 -c SHA256SUMS
```

To extract a divided run archive, concatenate its parts in filename order first. For example:

```sh
cat round2-paired.tar.gz.part-* > round2-paired.tar.gz
tar -xzf round2-paired.tar.gz
```
