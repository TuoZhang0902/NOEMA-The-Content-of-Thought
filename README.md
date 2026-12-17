# ReasonSpace

**Visual versus Position Supervision for Multi-Step Spatial Reasoning**

Columbia University · COMS W4776: Neural Networks and Deep Learning

We compare answer-only training (A), intermediate visual supervision (B), and intermediate position supervision (C) on four-step visual grid tasks. All conditions use Qwen2.5-VL-3B-Instruct, decoder LoRA, and the same four learned action slots. Intermediate labels are training targets, never additional inference inputs.

This is a controlled adaptation of visual-state supervision motivated by WM-VLM, with CODI as background. It is not a full reproduction of either system. Jev is historical motivation, not the training backend. The core scope is image-based reasoning.

## Current status

The [A/B/C comparison](experiments/core/train-v2-results.md) is complete. On 200 original multiple-choice test maps, A scored 79.5%, B 75.5% and C 77.0%. The [diagnostics](experiments/diagnostics/diagnostics.md) examine intermediate positions, wall edits and palette sensitivity.

[Experiment 3](experiments/core/coordinate/RESULTS.md) compared multiple choice with direct coordinates on the same 120 fresh map families. All three coordinate models solved more pairs. The results do not establish a reliable extra benefit from intermediate supervision. See the [research summary](experiments/research-progress.md) and [experiment index](experiments/README.md).

[Position supervision and slot interventions](experiments/ablations/README.md) compare 3B and 7B coordinate models on 200 validation maps. Increasing the 3B auxiliary weight improved position accuracy from 26.88% to 51.75%. Final accuracy moved from 54% to 49.5%.

[What happens when a wall blocks a move?](experiments/diagnostics/matched_walls/README.md) On 600 new map pairs, stronger position supervision improved tracking by 36.2 percentage points on free moves and 12.8 points on blocked moves. Final answers showed no clear improvement.

The root training code implements multiple choice. The coordinate experiment uses the patched source in the [Experiment 3 release](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/tag/noema-exp3).

Training and scoring default to **`--variants original`**. Saved extension records are retained but not selected. B's intermediate-frame targets are states along an original route, not appearance/wall augmentation variants.

The code has **one fixed-data training loop**. Generate data first, then train, then evaluate. Training never generates or rerenders maps. This refactor replaces the old `src.reasonspace.*` commands and the separate `paired/` runner. Use a new training output directory; historical round-one and paired checkpoints remain readable for inference, but their optimizer histories are not migrated into the new runner.

## Files

```text
src/
  data_tool/     Optional offline tools; not imported by training/evaluation
    generate.py  Create new dataset versions (current train-v2 already exists)
    validate.py  Audit saved labels, images, hashes and split separation
    grid.py      Offline movement simulation and image rendering
  coords.py      Pure coordinate checks and 0..35 position encoding
  dataset.py     Read fixed manifests/PNGs and build model inputs
  model.py       Frozen Qwen backbone + decoder LoRA + learned slots + B/C heads
  targets.py     B-only target features; optional spatial objective retained
  train.py       Shared fixed-data optimizer loop and checkpoint/log writing
  evaluate.py    Held-out scoring and optional perception diagnostics
data/            Fixed input images and labels
outputs/         Checkpoints, caches, logs, and predictions; Git-ignored
tests/           Data, model, resume, diagnostics, and coordinate-label tests
docs/            Proposal, experiment plan, data schema, and report outline
experiments/     Core results, diagnostics, historical reports and release checksums
requirements.txt One dependency specification
```

The pretrained backbone is `TrainingModel.backbone` in `model.py`; it is not a
separate model that needs another script. Original Qwen weights and the vision
tower are frozen. Decoder LoRA and four learned input slots train in A/B/C;
B/C also train an intermediate-state projection head. A never builds B targets.
Module/function docstrings explain inputs, outputs, trainable components, and
where training labels are kept outside the prompt.

The current workflow starts with the existing dataset:

```text
data/train-v2/train.jsonl + images/
          -> dataset.py (load + prompt + collate)
          -> model.py (Qwen backbone + adapters/slots)
          -> train.py (loss + updates + checkpoints)
          -> evaluate.py (val.jsonl, then final test.jsonl)
```

`data_tool/generate.py` is retained for reproducibility; skip generation when
using the prepared dataset. Neither generation nor validation runs as part of
training. The loader uses `coords.py` for coordinate checks; simulation and
rendering stay in `data_tool/grid.py` and load only for offline tools or optional
development diagnostics. Package `__init__.py` files contain documentation only.

## Environment on GCP

Use the branch containing this refactor (or main after it is merged), and run commands from the repository root. On a Linux GPU VM with a compatible NVIDIA driver, install Python 3.11 and the stack used by the archived experiments:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

The archived model revision is pinned to `66285546d2b821cf421d4f5eb2576359d3770cd3`. The historical GPU was an A100 40 GB. Other hardware and batch sizes need their own memory check. CPU data tools only require Pillow; the offline model tests use a tiny randomly initialized Qwen and do not download the pretrained 3B model.

```sh
python -m pytest -q tests
```

## 1. Obtain or generate fixed data

The core dataset is `data/train-v2/`: 2,000 original training tasks, 200 validation
tasks, and 200 final-test tasks. This is a new export, not the historical release.
All three splits have disjoint wall layouts and exclude the old extension maps.
Answer letters and wall-critical endpoints are balanced. The prepared export
uses coordinate labels on every initial and intermediate image.

The prepared dataset is already generated. To audit it, run only the validate
command below. Generate again only for an intentional new dataset version, using
a new output path (Pillow is sufficient; no GPU is needed):

```sh
python -m src.data_tool.generate core --output data/train-v2 \
  --extension-set data/extension_set --axis-labels
python -m src.data_tool.validate data/train-v2
```

The output must not already exist. Do not regenerate data between A/B/C runs.
`train.jsonl` contains all labels; A uses answers, B also uses intermediate
frames, and C also uses intermediate positions. All three use the same inputs.
Use `val.jsonl` for model selection, and reserve `test.jsonl` for final scoring.

For teammate transfer, send the prepared `reasonspace-train-v2.tar.gz` and its
SHA-256 file separately from Git. From the repository root on the GPU machine:

```sh
sha256sum -c reasonspace-train-v2.tar.gz.sha256
tar -xzf reasonspace-train-v2.tar.gz
python -m src.data_tool.validate data/train-v2
```

The archive extracts to `data/train-v2/`. Dataset files and transfer archives are
Git-ignored; push the code/docs, and send the archive separately. The old data
is now `data/extension_set/` with its original images and labels preserved locally.
This extension directory is also Git-ignored; only `data/.gitkeep` is tracked. It
is optional extension/development material, not current training or a fresh
final test. Its metadata is used only to exclude already exposed maps during
generation. See the [data schema](docs/data_pilot.md).

## 2. Fit A on eight fixed original examples

```sh
python -m src.train --condition A_answer --data-dir data/train-v2 \
  --variants original --limit 8 --output-dir outputs/A-eight-originals \
  --epochs 50 --seed 4776 \
  --batch-size 1 --grad-accum 1 --learning-rate 0.0002 \
  --dtype bfloat16 --gradient-checkpointing
```

This is an engineering fitting test, not a claimed accuracy improvement. Only scale up after checking the training loss and whether the eight original examples can be fitted. Keep held-out data separate from final confirmation data. Explicit `--rank`, `--alpha`, and `--lora-targets q_proj,k_proj,v_proj,o_proj` options control adapters; no settings are silently inherited from old output directories.

The loader selects `train.jsonl` for this dataset. A/B/C use the same rows and
training loop. `--limit 8` selects eight fixed training examples for debugging;
it does not create a separate dataset. Switch to a new output directory for
full training. B defaults to pooled cosine targets.

Outputs include `run.json` (resolved settings and data fingerprint), `metrics.jsonl` (per-update loss and gradients), `progress.json` (post-epoch training accuracy and predicted-letter counts; pair scores appear only when explicitly requested), `train-predictions.jsonl`, `metrics.json`, and `last.pt` (weights, optimizer, history, and random states).

Repeat the identical command with `--resume` to restore the last saved optimizer update. A checkpoint is written at every completed epoch and at `--save-every` update intervals. Changed manifests, targets, model settings, or training images are rejected. Resume does not regenerate data. To retain terminal output as well, append `2>&1 | tee training.log`.

## 3. Evaluate the saved model

```sh
python -m src.evaluate score --checkpoint outputs/A-eight-originals \
  --data-dir data/train-v2 --manifest val.jsonl --variants original \
  --output-dir outputs/A-eight-originals/development --device cuda
```

The evaluator writes predictions, accuracy, invalid counts, and predicted-letter
counts. Select settings on `val.jsonl`; after freezing settings, replace it with
`test.jsonl` and use a new output directory for final scoring. A/B/C must share
the same split and matched budget. Do not tune on the final test.

For the independent perception and one-step probes:

```sh
python -m src.evaluate diagnose --base --data-dir data/extension_set \
  --families 30 --seed 4776 --device cuda --dtype bfloat16 \
  --output-dir outputs/diagnostics/base

python -m src.evaluate diagnose --run-dir outputs/A-eight-originals \
  --data-dir data/extension_set --families 30 --seed 4776 \
  --device cuda --output-dir outputs/diagnostics/A-originals
```

These are 30 starting-position, 30 wall-identification, and 120 one-step questions. No-slot probe prompts are identical across models and differ from the official four-slot task. Compare `metadata.json` data fingerprints before comparing scores. Use `--prepare-only` without a model source for a CPU-only question export. Missing transition categories are not silently reported as measured.

Historical checkpoints remain readable, but their metrics belong to the old
data and cannot be compared directly to this new export. See the archived
[experiment results](experiments/historical/grid-training-results/README.md) for release
locations and reproduction details.

## Wall and appearance diagnostics

Training used original maps. The [wall-pair evaluation](experiments/diagnostics/wall_pairs/README.md) and [checkpoint comparison](experiments/diagnostics/wall_2b/README.md) examined held-out variants. The [coordinate protocol](experiments/core/coordinate/README.md) describes a separate set of fresh families. For manifests containing variants, use `--variants all` to include every view. See the [data guide](docs/data_pilot.md) for the optional paired training generator.

## Course materials

- [Proposal PDF](docs/proposal/reasonspace_proposal.pdf) and [editable source](docs/proposal/README.md)
- [Experiment design](docs/experiment_plan.md)
- [Final-report outline](docs/final/outline.md)
- [Historical results](experiments/historical/grid-training-results/README.md)

The final report is separate from the proposal: 4–6 main pages plus references, reproducible code, actual contributions, and limitations. The supplied handout gives December 14, 2:00 pm as the deadline. Team: Charles Gao, Tuo Zhang, and Jiahao Zhang.
