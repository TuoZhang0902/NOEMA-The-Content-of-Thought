# Four-step grid training results

The three groups answer the same question given an initial map, four moves and four possible endpoints. Group A trains on the final answer. Group B also predicts intermediate visual features. Group C also predicts the intermediate positions.

Each test pair has the same moves and choices. Changing one wall changes the correct endpoint. A pair counts as correct only if the model gets both endpoints right.

| Training group | First run, original development pairs | Second run, new pairs | Second run, original development pairs |
| --- | ---: | ---: | ---: |
| A, final answer | 4/60 | 2/64 | 1/60 |
| B, visual supervision | 2/60 | 0/64 | 0/60 |
| C, position supervision | 1/60 | 2/64 | 1/60 |

The first run used 2,000 original maps per group for one epoch. The second run used 128 pairs for four epochs. B put extra weight on the visual changes in the agent's starting and current cells. On the 64 new pairs, C gave the same answer before and after the wall edit 61 times. Neither auxiliary objective improved paired accuracy in this single-seed run.

## Saved files

[Download the complete training archive from the GitHub release](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/download/grid-training-2026-12-07/all-experiments.tar).

- `two-round-summary-zh.pdf` is the one-page Chinese summary.
- `results-summary.json` records the second run's final metrics. The official four-step development set and the new held-out set are reported separately.
- `v2_data.py`, `v2_pilot.py` and `preflight.py` are the scripts used for the paired run. The archive also contains the corresponding launcher.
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
