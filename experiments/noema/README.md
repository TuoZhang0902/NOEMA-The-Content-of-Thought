# Four-step grid navigation | Paper results

**Scope.** D and R were evaluated on the same 200 original validation maps at epoch 5, seed 4776. This is a descriptive, single-seed comparison. See [wall edits and state interventions](debug/README.md) for the 80-group debug evaluation and 60 intervention groups. The 1,600-group confirmation evaluation for D/R remains unrun. The [protocol](PROTOCOL_PHASE2.md) describes planned work as well as completed training.

## Results

D generated the correct endpoint on 198 of 200 maps (99.0%). All four candidate cells, wall flags and resulting positions were correct on those same 198 maps. R reached the correct endpoint on 98 maps (49.0%) and predicted all four positions correctly on 91 (45.5%). Both models succeeded on 98 maps, D alone on 100, R alone on none, and both failed on two. Of the 100 additional endpoints D solved, 90 came from trajectories with at least one attempted move into a wall.

| Ground-truth trajectory | Maps | D endpoint | R endpoint |
|---|---:|---:|---:|
| No wall encounter | 97 | 97 (100%) | 87 (89.7%) |
| At least one wall encounter | 103 | 101 (98.1%) | 11 (10.7%) |
| All | 200 | 198 (99.0%) | 98 (49.0%) |

A move beyond the board counts as a boundary event. Only a move into an occupied cell counts as a wall encounter. The two trajectory groups can differ in difficulty. These groups do not control for other map properties.

![Endpoint accuracy and wall behavior across five epochs](validation.png)

[Vector PDF](validation.pdf) · [D wall loss and R behavior](wall_dynamics.pdf) · [Per-update D training loss on wall labels](wall_ce.csv) · [Epoch 5 per-map comparison](paired.csv) · [All epoch counts](summary.json)

**Figure caption.** A. Free-running endpoint accuracy on 200 validation maps per epoch. B. Given the true prior position at steps 2–4, R increasingly agreed with a rule that moves one cell and clips coordinates to the board, ignoring interior walls (600 transitions). Correct stops on the 120 wall encounters fell from 35 to 11, with a small rebound from 7 at epoch 4. The same maps recur across epochs and steps.

## Where R failed

| Epoch 5 | Step 1 | Step 2 | Step 3 | Step 4 |
|---|---:|---:|---:|---:|
| R given true previous position | 78.5% | 82.0% | 76.5% | 81.0% |
| R given its own previous prediction | 78.5% | 68.5% | 54.0% | 49.0% |

The first step uses the image and first action in both modes. Only 4 of 43 maps with an incorrect first step ended correctly. Even when the previous free-running prediction was correct, R entered the wall in 61 of 67 wall encounters at steps 2–4.

Given the true previous position, R handled 381/393 open moves and 87/87 boundary attempts correctly. It stopped on 11/120 wall encounters and entered the wall on the remaining 109. Its predictions agreed with the rule that ignores walls on 577/600 transitions (96.2%). R corrected 11 errors made by this rule and introduced 12 erroneous stops on open moves, giving 479 correct transitions versus 480 for the rule. This agreement describes outputs. It cannot establish whether R consulted the image internally.

**Example.** On `val-4step-00065`, both models reached cell 54 after two moves. The next two moves were left, toward a wall at 53. D stayed at 54 twice. R predicted 53 and then 52. Coordinates use row followed by column, both one-based.

## Method and limits

Both runs used Qwen2.5-VL-3B-Instruct, the same 2,000 original training maps in identical minibatch order, four actions per map, a frozen vision encoder, rank-8 LoRA on query and value projections, and 2,500 optimizer updates over five epochs. We used the prespecified fifth epoch. D saw all four moves and generated a structured sequence of attempted cells, wall flags, resulting positions and a final answer. R saw the map and current action at each step. After step 1 it received a learned embedding of one of 36 cells, using true positions in training and predicted positions during free rollout. Its fourth prediction was its answer.

The models differ in supervision, action visibility, representations, readout and computation. The comparison cannot isolate the effect of wall labels, establish a local optimum or demonstrate causal use of an intermediate state. A future intervention could test whether following an injected position and responding to a wall edit dissociate. The D/R validation comparison is exploratory under the frozen plan.

## Reproduce the analysis

From the repository root, run `python3 -B experiments/noema/verify.py` with Python 3.10 or later. The columns are epoch, D endpoints, R endpoints, R exact position trajectories, R correct wall stops and R agreement with the wall-ignoring rule. Run `python3 -B experiments/noema/figure.py` with Matplotlib to rebuild the figure. Neither step requires a GPU or model weights.

[validation.jsonl](validation.jsonl) contains the map geometry, actions, targets, D text and R predictions for every map and epoch. In the CSV, keep coordinate sequences as text. The last three baseline predictions each use a fresh true previous position. The JSON summary stores counts, with absent counters equal to zero. The two archive hashes identify the original local bundles. The [source directory](source/) contains selected frozen implementation files for reading, with original imports preserved. It is not a standalone training distribution. Images, optimizer states and checkpoints are excluded.

## Other evidence for the paper

- [Original A/B/C multiple-choice test](../core/train-v2-results.md) and [coordinate ablations](../ablations/README.md) use different readouts or checkpoint rules. Keep the test and validation tables separate.
- [4A](phase1/4A_DIAGNOSTICS.md) evaluates paired wall edits on earlier models. [4B and 4C](phase1/4BC_DIAGNOSTICS.md) cover single-step probes and activation changes. [4D](phase1/4D_DIAGNOSTICS.md) covers prompted decomposition, including the [debug exception](phase1/AMENDMENT.md). These Chinese reports and their JSON scores predate D/R. File references inside historical reports and the protocol refer to the original research workspace.
