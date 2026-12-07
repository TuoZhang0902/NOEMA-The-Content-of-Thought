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

Run these commands from the repository root:

```sh
python -m src.data.generate --output data/pilot-dev-v0
python -m src.data.validate data/pilot-dev-v0
python -m unittest discover -s tests -v
```

The generator requires a new output directory. Use the validator directly for an existing dataset. Root-level `data/` contains dataset artifacts; `src/data/` contains the code that produces and checks them.

## Planned model pipeline

Add these modules when they are implemented; they do not exist yet:

- `models/vlm.py`: shared VLM, learned slots, and prediction heads.
- `training/dataset.py`: load saved examples and prepare model inputs and targets.
- `training/visual_targets.py`: extract and cache frozen visual supervision features.
- `training/train.py`: shared training entry point, selecting A/B/C through configuration.
- `evaluation/evaluate.py`: generate predictions and score final answers.
- `evaluation/analyze.py`: paired family metrics, bootstrap comparisons, and figures.

Keep dataset generation separate from training-time data loading. All A/B/C conditions share the model and training pipeline; their supervision objectives differ.

See the [data guide](../docs/data_pilot.md) and [experiment plan](../docs/experiment_plan.md#planned-modules) for the input schema and experimental requirements.
