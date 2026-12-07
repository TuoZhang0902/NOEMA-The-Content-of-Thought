# ReasonSpace development pilot

This CPU-only pilot provides data for checking whether a vision-language model can read the grid, follow one move, and consume a four-move example. It includes 60 one-step families and 60 four-step families generated with seed 4776. Each family contains four views with the same starting cell, actions, and ordered candidate cells.

## Run from the project root

Verified with Python 3.11.7 and Pillow 10.2.0.

```bash
python -m pip install Pillow==10.2.0
python -m unittest discover -s tests -v
python -m src.data.generate --output data/pilot-dev-v0
python -m src.data.validate data/pilot-dev-v0
```

The generator writes to a new directory. Use a fresh output path for another run. For a quick smoke test add `--one-step 2 --four-step 2`. The validator should report 120 families, 480 views, 360 distinct wall layouts, and 1,680 PNGs with the default settings. These counts describe generated examples. The neural pilot requires a separate model run.

## What goes into a model

| File | Data and intended use |
| --- | --- |
| `inputs.jsonl` | Each row gives the relative path to the initial image, an ordered list of moves, and four ordered candidate cells. The bookkeeping fields are `family_id`, `variant`, and `horizon`. Build the prompt from the image pixels, moves, and candidates. Keep file names, identifiers, and variant tags out of the prompt. |
| `targets.jsonl` | Join on `(family_id, variant)`. `answer_index` is zero-based in the shared candidate list. `positions[t]` and `frames[t]` give the true cell and PNG immediately after move `t+1`. Start and wall coordinates support audits. The scorer or auxiliary training code reads this manifest separately. |
| `metadata.json` | Includes split, seed, renderer size, candidate-letter frequencies, rejected families, JSONL hashes, and a hash of each distinct wall layout. Reserve these map hashes when building later train and test splits. |

Cells use one-based `(row, column)` coordinates from the top left. The red ring in the original palette is the agent. A filled brick is a wall. A blocked move consumes the instruction and leaves the agent where it was. Position classes use `6 * (row - 1) + column - 1`.

## An example a teammate can check by eye

Open `images/dev-4step-0002/original/step-0.png` and the corresponding `relevant/step-0.png`. The agent starts at (4, 5). The instructions are up, down, left, down. Choices A through D are (5, 5), (5, 4), (2, 3), and (3, 2).

| View | After up | After down | After left | After down | Answer |
| --- | --- | --- | --- | --- | --- |
| Original | (3, 5) | (4, 5) | (4, 4) | (5, 4) | B |
| Relevant wall edit | (3, 5) | (4, 5) | (4, 5) | (5, 5) | A |

The relevant edit moves the wall at (6, 4) to (4, 4). That blocks the third instruction. The irrelevant edit preserves the entire original route. The appearance edit preserves the wall map and route while changing the palette.

## Choices made for this development export

Maps have 4–8 walls. The default render is 336 × 336 pixels. Two distractors are sampled from cells that are clear in all four views, with preference for cells within the movement horizon. The generator accepted 60 of 76 one-step candidates and 60 of 64 four-step candidates. Rejected candidates had no eligible wall relocation that changed the endpoint. The resulting families therefore represent maps that admit both required edits. Both palettes are available for development. Choose a separate unseen style for final testing.

## Before the main experiment

1. Run the one-step perception check on the 60 development originals. Record each prediction and inspect blocked moves and row/column mistakes. The project plan suggests 51/60 as a diagnostic threshold. Check both development palettes.
2. On four-step development examples, move only the agent one cell and measure whether the proposed frozen frame features change. Compare with identical-frame and style-change controls. Record the checkpoint revision, feature extraction site, and processor resolution.
3. Prepare fresh training originals disjoint from the pilot for gradient and checkpoint checks. Verify identical shared initialization, gradients reaching slots/adapters, checkpoint reload, peak memory, and time per update for A/B/C. Use measured costs to set the final dataset size and update budget.
4. Generate map-disjoint train, development, and test splits after fixing the data and rendering choices. Train on original views. Keep all variants of each base map together and compare hashes across splits. The proposed counts of 2,000/100/400 are scheduling estimates.
5. Freeze the protocol before scoring the final test set. For the primary outcome a family counts only when both the original and relevant wall-edit answers are correct. Compare C minus B on those paired families and report the bootstrap interval.
