# Experiment 1B · Can we decode the current cell from B?

2026-12-13 · train-v2 · frozen B best.pt (epoch 2)

We scored 2,000 maps × 4 post-move positions. Each fold holds out 400 maps from the probe. **B trained on every one of these maps.** This measures linear readout on familiar maps. It does not measure generalization of B or causal use of a slot.

| Fit probe on | Read from | Correct / 8,000 | Cell accuracy | All four / 2,000 |
| --- | --- | ---: | ---: | ---: |
| True image targets | True image targets | 7,854 | 98.18% | 1,908 |
| True image targets | B predictions | 418 | 5.23% | 0 |
| B predictions | B predictions | 1,980 | 24.75% | 52 |
| Layer 18 slots | Layer 18 slots | 1,303 | 16.29% | 10 |

Each probe reads a single normalized vector. Use the [Experiment 1](../target_probe/README.md) ridge rule, map order, seed and folds. Transfer keeps the target probe and its training mean fixed. These are exact 36-cell predictions, unlike the four-choice task. Shuffled training trajectories give 210/8,000 on predictions and 200/8,000 on slots. Always returning the known start gives 2,205/8,000. Applying moves to the known start with boundaries only gives 5,186/8,000. Both rules have privileged access to the true start.

The shared prediction probe scores 40.25%, 22.75%, 19.10%, 16.90% by step. On the 2,814 steps where removing walls changes the current cell, it scores 553/2,814. Mean cosine loss is 0.010740 for fixed epoch 2 predictions versus 0.007783 for the normalized training target mean. Neither the loss comparison nor the probe establishes why the discrepancy arose.

## Exploratory checks after the primary run

Separate probes for each step give 27.81% overall on predictions and 26.16% on slots. Scaling the shared ridge penalty by 0.1 or 10 gives 27.76% or 20.06% on predictions. Probe choices affect accuracy. The auxiliary head is linear before normalization, so a better score after projection does not imply information was created.

A different probe trained to recover the starting cell from B predictions scores 5,432/8,000 (67.90%). Even when current and starting cells differ, the corresponding probes decode start on 3,809/5,795 versus current on 1,069/5,795. Starting labels repeat across steps. This comparison motivates controlled tracking tests, without establishing which features drive answers.

## Reproduce locally

Use the [Experiment 1 archive and manifest](../target_probe/README.md). From repository root, use Python with torch 2.10.0, transformers 5.6.0, peft 0.19.1, accelerate 1.13.0 and Pillow. The original training run used torch 2.6.0 on CUDA. Local inference used Apple MPS, bfloat16 backbone, float32 auxiliary projection on CPU. CUDA parity is untested.

```sh
source .venv-1b/bin/activate
snapshot=$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("Qwen/Qwen2.5-VL-3B-Instruct", revision="66285546d2b821cf421d4f5eb2576359d3770cd3", cache_dir="outputs/1b/direct", allow_patterns=["*.json","*.txt","*.jinja","*.safetensors"]))')
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 python -B -m experiments.diagnostics.predicted_probe.extract "$snapshot" --batch 8
python -B -m experiments.diagnostics.predicted_probe.score
```

The extractor restores the full checkpoint before dropping decoder blocks after the layer-18 hook. Only causal slot residuals and head outputs are used. No final logits are scored. The first four maps matched exactly at batch sizes 4 and 8. Reapplying the saved head to the first block reproduced its predictions exactly. Extraction resumes from existing 40-map blocks in ignored outputs/1b/features. Use a clean output location if changing configurations. The scorer checks all IDs in manifest order, consistent checkpoint/device/batch, and the original 7,854-hit reference. [Full results](results.json).
