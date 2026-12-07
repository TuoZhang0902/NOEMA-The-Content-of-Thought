# Experiment records

No visual-grid model runs or results are available yet.

Create `pilot/` for perception, target-sensitivity, and training smoke checks, and `abc/` for the controlled A/B/C runs once they are performed. Keep compact JSON/CSV metrics, analysis figures, and run notes here. Each run should record:

- Source commit, model and processor revisions, dataset versions/checksums, and split manifests.
- Actual configuration, seed, initialization, update budget, memory, and runtime.
- Metrics and per-family predictions for original/relevant/irrelevant/appearance variants.
- Checkpoint and frozen-feature-cache locations, plus commands to reproduce the run.

Store large checkpoints, feature tensors, and full logs under Git-ignored `outputs/` or at a documented external artifact location. Copy figures selected for the final report into `docs/final/figures/` when needed. Never present planned runs as completed results.
