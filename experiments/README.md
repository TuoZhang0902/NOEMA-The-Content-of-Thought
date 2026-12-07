# Experimental evidence

No visual-grid model runs or results are available yet. The empty `text/test_jev_api.py` is historical scaffolding, not a test of the revised experiment.

For the A/B/C study, record:

- Development pilot samples, any renderer revision, one-step accuracy, visual-target sensitivity, measured memory and time.
- Frozen source/configuration/model revisions, split manifests, seed, update budgets, and head parameter counts.
- Checkpoint locations and compact per-family predictions for original/relevant/irrelevant/appearance variants.
- Analysis outputs for the paired C−B primary contrast, other outcomes, error cases, and cost.

Recommended future subfolders are `visual_grid/pilot/`, `visual_grid/manifests/`, `visual_grid/predictions/`, and `visual_grid/figures/`. They are not populated in this documentation update. Large images, target tensors, and weights should use a documented external artifact location; compact JSON/CSV summaries may be tracked.

The earlier standalone text/oracle MVP, if used, validates a different task and must not be cited as visual training evidence.
