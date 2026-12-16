# Fixed data and extension schema

## Current core dataset

`data/train-v2/` contains `train.jsonl` (2,000 originals), `val.jsonl` (200),
`test.jsonl` (200), `images/`, `metadata.json`, `README.md`, and `audit.json`.
All examples are four-step tasks. Each record saves `family_id`,
`variant` (always `original`), `horizon`, `image`, `actions`, `choices`,
`answer_index`, `start`, `walls`, `positions`, and `frames`.
Only `image`, `actions`, and `choices` are model inputs. Other fields are
supervision/audit data. The same manifest serves A/B/C; it is not three datasets.

Generate once with `python -m src.data_tool.generate core --output data/train-v2
--extension-set data/extension_set --axis-labels` (put the command on one line).
Validate with `python -m src.data_tool.validate data/train-v2`. Counts and seed are
explicit CLI options. Each split size must be a positive multiple of eight.
The prepared export has seed 4777 and coordinate axes. It balances answer letter
and whether removing all walls would change the final position; this controlled
sampling distribution should be stated in the report.

Split wall maps are disjoint and exclude all 360 extension layouts. This does
not establish disjointness from unavailable historical training releases; use
new output directories and do not combine old and new data or metrics. The test
split is reserved for final scoring. Coordinates are one-based (row, column),
answers are zero-based choice indices. All image paths are relative to the data
root. A blocked move consumes one instruction and leaves position unchanged.
Metadata stores manifest/image SHA-256 hashes and generation settings.

Transfer `reasonspace-train-v2.tar.gz` and its SHA-256 file to the teammate,
verify the checksum and extract from the repository root on GCP. The resulting
path is `data/train-v2/`. Train from these saved files; no generation happens
inside the training loop. The core data and archive are Git-ignored.

## Optional extension data (previous development pilot)

The local, Git-ignored `data/extension_set/` (renamed from the development pilot) has 60 one-step and 60 four-step families, each with original, relevant wall edit, irrelevant wall edit, and appearance variants. Both palettes are for development. Reserve a separate final style and maps for final confirmation.

```sh
python -m src.data_tool.validate data/extension_set
python -m src.data_tool.generate pilot --output data/pilot-local
```

Join `inputs.jsonl` and `targets.jsonl` by `(family_id, variant)`. Inputs contain image, actions, and four candidate cells. Targets contain simulator state, intermediate positions and images, and a zero-based answer index. Coordinates are one-based `(row, column)` on a 6 by 6 grid. Blocked moves consume an action and leave the agent in place. The model never receives target state coordinates or target frames as inference inputs.

## Deferred paired-data extension

```sh
python -m src.data_tool.generate paired --project . --output data/paired-v1 \
  --n-train 8 --n-hold 64 --seed 120789 --axis-labels
```

This excludes layouts recorded in `data/train-v1/split_layouts.json`; obtain that historical manifest from the archived release first (see experiments/historical/grid-training-results/README.md). Additional past layouts can be supplied with `--exclude-metadata`. The generator saves `train.jsonl`, `hold.jsonl`, PNGs, and checksums under exactly `data/paired-v1/`. It does not load a model or start training. Reopening that directory requires the same generation settings; existing data is not silently replaced.

This export stores original/relevant pairs and four held-out variants for optional extensions. The current trainer and scorer default to original rows only; the additional rows are not used unless explicitly enabled. Each flat record stores `family_id`, `variant`, `image`, `actions`, `choices`, `answer_index`, `positions`, `frames`, `start`, and `walls`. The loader passes only image/actions/choices into the prompt. Training condition A ignores the auxiliary targets, B learns visual features, and C learns position classes.

The existing 2,000-example release with `A_answer.jsonl`, `B_visual.jsonl`, and `C_position.jsonl` is also accepted by the same trainer. These are three label views of the same examples, not three disjoint training sets.

Use new output directories when changing data generation settings or training settings. Keep final evaluation data out of prompt, learning-rate, and epoch selection.

## Current original-only core

Use `data/train-v2/` for the current A/B/C comparison. Training and scoring default to `--variants original`; `--limit 8` selects eight original records after filtering. In `extension_set`, the original-only subset has 60 one-step and 60 four-step records. The remaining saved views are deferred extensions, not additional active methods or training stages. Do not delete them solely to restrict a run.
