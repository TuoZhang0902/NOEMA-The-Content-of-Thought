# Experiment configurations

`visual_grid_protocol.json` is the agreed **planning specification**, not an executable trainer configuration. No current loader consumes it.

Null revision, LoRA, optimizer, update, precision, batch, and lambda values must be filled after the development pilot, then frozen before confirmation. Dataset sizes are scheduling defaults until measured throughput and precision support a final choice. Keep A/B/C matching and record target-encoder/cache details.

Do not infer a completed run from this file. Save the actual implementation configuration and its hash with each checkpoint and result table.
