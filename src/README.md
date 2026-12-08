# Source code

## Implemented data tools

```text
src/
  data/
    grid.py       Deterministic moves and 36-class cell encoding
    render.py     Grid image rendering
    generate.py   Development families, edits, PNGs, and labels
    validate.py   Independent trajectory and image checks
```

From the repository root, generate a fresh local sample, validate the tracked pilot, and run the repository tests.

```sh
python -m src.data.generate --output data/pilot-local
python -m src.data.validate data/pilot-dev-v0
python -m unittest discover -s tests -v
```

The generator requires a new output directory. Use the validator directly for an existing dataset. Root-level `data/` contains the datasets, and `src/data/` contains the code that produces and checks them.

## Model, training and evaluation

The [Task A guide](reasonspace/README.md) gives the data, environment, training and scoring commands for the answer-only baseline.

| Source | Role |
| --- | --- |
| [Shared model](reasonspace/models/vlm.py) | Applies decoder LoRA, inserts learned action slots, and computes the answer and auxiliary outputs. |
| [Training data loader](reasonspace/training/dataset.py) | Loads the selected condition and builds image and text inputs. |
| [Visual targets](reasonspace/training/visual_targets.py) | Computes and caches the frozen visual features used by B. |
| [First-round trainer](reasonspace/training/train.py) | Trains A, B or C, saves checkpoints, and resumes interrupted runs. |
| [Evaluation](reasonspace/evaluation/evaluate.py) | Scores four candidate endpoints and reports per-view and paired accuracy. |
| [Second-round experiments](reasonspace/paired/) | Generates edited map pairs and trains the paired variants. |

See the [data guide](../docs/data_pilot.md) for the development schema and the [two-round report](../experiments/abc/grid-training-results/README.md) for the measured results.
