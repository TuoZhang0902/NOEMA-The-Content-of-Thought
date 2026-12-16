# Experiment 3 · Can coordinate answers reveal a benefit from position supervision?

December 14, 2026 · [Protocol](README.md) · [Training](results/training.json) · [Predictions](results/predictions.json) · [Summary](results/summary.json)

**C solved one fewer pair than A in each format.** The primary interaction was 0.00 percentage points (95% paired bootstrap interval −10.00 to +10.00). These data do not establish a gain or equivalence. The question concerns the extra benefit of supervision when the format changes, distinct from how often each model succeeds.

## What counted as success

Each family includes an original map and a wall edit that changes the correct endpoint. Both predictions must be correct. The other two views keep the original endpoint. Switch counts measure changed predicted cells relative to the original, regardless of correctness. Each column has denominator 120.

| Format | Model | Original correct | Edited correct | Both correct | Relevant switches | Irrelevant switches | Palette switches |
|---|---|---:|---:|---:|---:|---:|---:|
| MCQ | A | 66 | 61 | 13 (10.8%) | 15 | 6 | 10 |
| MCQ | B | 68 | 59 | 14 (11.7%) | 20 | 17 | 14 |
| MCQ | C | 63 | 62 | 12 (10.0%) | 16 | 10 | 18 |
| Coordinates | A | 57 | 60 | 20 (16.7%) | 44 | 20 | 32 |
| Coordinates | B | 57 | 60 | 23 (19.2%) | 40 | 24 | 36 |
| Coordinates | C | 58 | 51 | 19 (15.8%) | 42 | 22 | 38 |

## Paired differences

Values are percentage points with descriptive 95% percentile intervals from 10,000 joint family resamples (seed 47761214). Interaction subtracts the MCQ contrast from the coordinate contrast.

| Contrast | MCQ | Coordinates | Interaction |
|---|---:|---:|---:|
| C−A (primary) | −0.83 [−8.33, 6.67] | −0.83 [−6.67, 5.00] | 0.00 [−10.00, 10.00] |
| B−A | +0.83 [−5.00, 6.67] | +2.50 [−3.33, 9.17] | +1.67 [−6.67, 10.83] |
| C−B | −1.67 [−8.33, 5.00] | −3.33 [−9.17, 2.50] | −1.67 [−10.83, 8.33] |

B had the highest coordinate count, but its three-pair lead over A is uncertain. Exploratory within-model changes were +7 pairs for A, +9 for B and +7 for C. All three made more switches on relevant edits and also on irrelevant edits and recoloring. For example, C changed answers on 42 relevant edits and 38 palette changes. Increased sensitivity alone gives weak evidence of selective wall tracking. All three had fewer correct original views with coordinates.

## Verification and limits

The new models used 2,000 training and 200 validation examples for five epochs each. Minimum validation digit loss selected epochs 4/3/3 for A/B/C (51.0%, 51.5%, 50.5% validation exact match). Historical MCQ models used epoch 2. All 2,880 records matched the frozen manifest by family, variant and endpoint. Recomputing the summary reproduced the saved values. This audit used saved predictions. One training seed and four-action trajectories limit inference. The format change also affects prompts, possible answers and training loss.

## Reuse

With both NOEMA-3 archives and SHA256SUMS from the experiment owner or release, use a fresh directory and the training environment. The result archive contains three coordinate checkpoints with trainable tensors. The source archive provides the matching patched code and frozen views. The pinned Qwen/Qwen2.5-VL-3B-Instruct base must be accessible. Historical MCQ weights are separate.

```bash
shasum -a 256 -c SHA256SUMS
tar -xzf NOEMA-3.tar.gz
tar -xzf NOEMA-3-results.tar.gz -C NOEMA-3
cd NOEMA-3
python - <<'PY'
import json
from pathlib import Path
from compare import summarize
assert summarize(json.loads(Path("runs/predictions.json").read_text())) == json.loads(Path("runs/summary.json").read_text())
print("Summary verified")
PY
# Optional GPU inference with the saved weights, no training
python -c 'from compare import score; print(score("digits", "B")[:2])'
```
