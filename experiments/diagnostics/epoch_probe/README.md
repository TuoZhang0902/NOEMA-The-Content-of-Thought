# Experiment 1D · C checkpoint timing

2026-12-13 · Qwen2.5-VL-3B · frozen train-v2 C, seed 4776

Does the position task improve after the checkpoint chosen by minimum validation answer loss? We scored best.pt (epoch 2) and last.pt (epoch 5, step 2500). No checkpoint reselection or test evaluation.

| Diagnostic | Epoch 2 | Epoch 5 |
| --- | ---: | ---: |
| Native position head, train | 350/8,000 | 2,034/8,000 |
| Native position head, validation | 28/800 | 202/800 |
| Native position CE, validation | 3.6013 | 2.4633 |
| Native head, all four correct on validation | 0/200 | 6/200 |
| Shared probe, validation | 175/800 | 256/800 |
| Step-specific probes, validation | 231/800 | 277/800 |
| Final answer accuracy, archived validation | 77.5% | 81.0% |
| Final answer CE, archived validation | 0.6145 | 0.8344 |

The original head improved on both splits. Exact tracking remains limited. For scale, a rule given the true start and always returning it scores 233/800 on validation. Applying actions with boundary checks while ignoring walls scores 531/800. These references bypass visual localization. The 36-way position task differs from final four-choice scoring. Changes over training do not isolate a causal effect of position supervision. Validation previously selected checkpoints.

## Reproduction

Use [1B setup](../predicted_probe/README.md) and the original [1C epoch-2 C cache](../slot_probe/README.md). Run from repository root with the same snapshot variable and environment.

```sh
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 python -B -m experiments.diagnostics.epoch_probe.extract "$snapshot"
python -B -m experiments.diagnostics.epoch_probe.score
```

Layer 18, MPS, batch 8, CPU float32 native head. Training probe metrics use the same five map folds as 1C. Validation probes fit only training maps, using the same normalized ridge rule. Native head consumes raw states. The scorer checks manifest and checkpoint hashes, family order and the three epoch-2 reference counts. [Full results](results.json). Cached features stay in outputs/1d.
