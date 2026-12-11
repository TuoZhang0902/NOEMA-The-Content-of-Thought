# Train and evaluate Task A

Task A predicts the agent's final grid cell from the starting image, a list of moves, and four candidate cells. The model learns from the correct answer letter. It uses a frozen Qwen2.5-VL vision encoder, LoRA adapters on the language decoder, and learned input slots after the moves. [Model implementation](models/vlm.py)

## Read the published baseline

| Task A run and evaluation split | Original map correct | Endpoint correct across all views | Original and relevant edit both correct |
| --- | ---: | ---: | ---: |
| Round 1, official one-step control | 32/60 (53.3%) | 116/240 (48.3%) | 2/60 (3.3%) |
| Round 1, official four-step development | 23/60 (38.3%) | 95/240 (39.6%) | 4/60 (6.7%) |
| Round 2, new four-step held-out families | 31/64 (48.4%) | 117/256 (45.7%) | 2/64 (3.1%) |
| Round 2, official four-step development | 24/60 (40.0%) | 98/240 (40.8%) | 1/60 (1.7%) |

Each evaluation family has four views. One wall edit changes the correct endpoint, one wall edit preserves the route, and one view changes the appearance. The middle column counts individual answers across those views. The last column counts a family only when A gets both the original and endpoint-changing edit right. In round 1 a rule using only the four candidate coordinates also got 95/240 on the official four-step set. [Experiment results and diagnostic](../../../experiments/abc/grid-training-report.md)

## Get the inputs

Clone the merged main branch. Run the remaining commands from the repository root.

```sh
git clone --branch main https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought.git
cd NOEMA-The-Content-of-Thought
```

The release contains the exact training data, trained adapters, and predictions. Check the expected 283,064,320 bytes and the SHA-256 digest before extracting. Both official development splits are in the checkout at `data/pilot-dev-v0`.

```sh
mkdir -p outputs/release
archive=outputs/release/all-experiments.tar
curl -fL https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/download/grid-training-2026-12-07/all-experiments.tar -o "$archive"
test "$(wc -c < "$archive")" -eq 283064320 &&
  (cd outputs/release && shasum -a 256 -c ../../experiments/abc/grid-training-results/all-experiments.tar.sha256) &&
  tar -xOf "$archive" round1-code-data.tar.gz | tar -xzf - data/train-v1
```

The expected digest is `a85ed66a69bbd4420f23be89db13b930e7f7db9c8ffbb0b00cec4547e41709b3`. On a Linux host with GNU coreutils, `sha256sum -c` also reads the checksum file. The extracted `data/train-v1/A_answer.jsonl` contains 2,000 four-step examples.

## Use the archived checkpoint or train A from scratch

To inspect the original results immediately, extract the trained weights, run configuration, per-update training metrics, and saved predictions. Reading the saved scores takes no GPU.

```sh
tar -xOf "$archive" round1-full-A_answer.tar.gz.part-aa round1-full-A_answer.tar.gz.part-ab |
  tar -xzf - outputs/runs/full/A_answer outputs/scores/full/A_answer
run=outputs/runs/full/A_answer
cat outputs/scores/full/A_answer/h4/metrics.json
```

To run inference or training, set up a Python 3.11 environment. The archived run used a single NVIDIA A100-SXM4-40GB, CUDA PyTorch 2.6.0+cu124, Transformers 5.6.0, PEFT 0.19.1, and Pillow 12.3.0. On a Linux GPU host with a compatible NVIDIA driver, install the matching stack. For the first model load, allow access to Hugging Face or pre-cache `Qwen/Qwen2.5-VL-3B-Instruct` at revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. The model loader pins that revision.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r src/reasonspace/requirements.txt 'Pillow==12.3.0'
```

For a **fresh round 1 run**, use the following command. To score the archived weights, keep the previous value of `run` and go directly to evaluation. The archived configuration used one epoch, 250 optimizer updates, an effective batch of eight, and answer cross-entropy. Each training family contributes one original map.

```sh
run=outputs/reproduce-r1/A_answer
python -m src.reasonspace.train --condition A_answer \
  --data-dir data/train-v1 --output-dir "$run" --device cuda --dtype bfloat16 \
  --epochs 1 --seed 4776 --batch-size 1 --grad-accum 8 --gradient-checkpointing \
  --rank 8 --alpha 16 --learning-rate 0.0002 --weight-decay 0.01
```

The trainer writes `run.json` (configuration, data hashes and software versions), `metrics.jsonl` (one row per update), and `last.pt` (trainable weights and optimizer state). To resume an interrupted round 1 run, repeat the command with `--resume`.

## Evaluate either round 1 checkpoint

Score the one-step control and four-step development set separately. Each contains 60 families. Use a new score directory for each evaluation.

```sh
for horizon in 1 4; do
  python -m src.reasonspace.evaluate_training --run-dir "$run" \
    --data-dir data/pilot-dev-v0 --device cuda --horizon "$horizon" \
    --output-dir "$run/scores/h$horizon"
done
```

Read `metrics.json` for `accuracy_by_variant` and `original_and_relevant`. To get the overall view count in the table, sum the four variant numerators and denominators. Use `predictions.jsonl` to see each family's answer, predicted letter index, and four candidate logits.

## Run the round 2 paired experiment for A alone

Round 2 starts again from the pretrained model. It trains on 128 families with two views each, evaluates on 64 new families with four views each, and also scores the official four-step set. Extract the historical diagnostic layout hashes so that the generator excludes the same prior maps. Run this after the training data extraction above.

```sh
diag=outputs/release/diag32-metadata.json
tar -xOf "$archive" round1-diagnostics.tar.gz.part-aa round1-diagnostics.tar.gz.part-ab |
  tar -xzOf - diag32-1796694891784/maps/metadata.json > "$diag"
python -m src.reasonspace.paired.v2_pilot --project . --condition A_answer \
  --output outputs/reproduce-r2-A --exclude-metadata "$diag" \
  --n-train 128 --n-hold 64 --epochs 4 --seed 120789 --batch-size 4 --lr 0.0002
```

The run saves its split manifest hashes in `outputs/reproduce-r2-A/data/metadata.json`. Under `outputs/reproduce-r2-A/A_answer/`, `weights.pt` holds the trained parameters and `metrics.json` reports `train`, `hold`, and `official_h4` separately. The corresponding `*-predictions.jsonl` files allow review by family. [Archived round 2 metrics](../../../experiments/abc/grid-training-results/results-summary.json)

## Next A-only diagnostic

The archived paired model got both training endpoints right on only 3/128 families. On the new held-out split it changed its answer on only 2/64 endpoint-changing edits. First test whether A can fit both sides of a small training set. For example, rerun the paired command with `--n-train 8 --n-hold 64 --epochs 50` and a new output directory. Inspect `train.primary_original_and_relevant` alongside the per-family predictions. If A cannot fit those eight pairs, inspect the initial images, candidate ordering, labels and answer logits for the failed pairs. Once it can, measure overall and paired accuracy on held-out families with the settings fixed. This is a proposed diagnostic for Task A.

## GCP: diagnose A before increasing the training budget

Use a Linux GCP VM with an NVIDIA GPU and the CUDA environment above. This guide does not create cloud resources or start a model-serving endpoint. Check `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"` before loading the model. The historical run used an A100 40 GB; other GPU types and batch sizes need their own memory check. A successful CPU test is not a benchmark of the full pretrained model.

### 1. Prepare development probes locally (no GPU or model download)

```sh
python -m src.reasonspace.evaluation.diagnose_a --prepare-only \
  --data-dir data/pilot-dev-v0 --families 30 --seed 4776 \
  --output-dir outputs/diagnostics/prepared
```

This writes 180 questions on 30 development originals: 30 starting-position probes, 30 wall-identification probes, and 120 one-step probes (all four directions on every map). Each movement label is replayed independently. Testing all four directions avoids inheriting the original one-step action selection, which requires an endpoint-changing wall edit and therefore omits boundary-blocked actions. Candidate letters are balanced within each task up to rounding. Labels are derived from simulator state and replay-checked. Questions expose no target coordinates except their candidate answers. `cases.jsonl` is a labeled diagnostic artifact, not a file to pass wholesale into the model.

### 2. Compare the pretrained model with the archived A checkpoint on GCP

After downloading the release and extracting the A checkpoint as described above:

```sh
python -m src.reasonspace.evaluation.diagnose_a --base --device cuda --dtype bfloat16 \
  --data-dir data/pilot-dev-v0 --families 30 --seed 4776 --batch-size 1 \
  --output-dir outputs/diagnostics/base

python -m src.reasonspace.evaluation.diagnose_a --run-dir outputs/runs/full/A_answer --device cuda \
  --data-dir data/pilot-dev-v0 --families 30 --seed 4776 --batch-size 1 \
  --output-dir outputs/diagnostics/archived-A
```

Use the same data, family count, seed, horizon, and variant for both commands. Compare `metadata.json`'s `data_sha256` values before comparing scores. Each output contains `cases.jsonl`, `predictions.jsonl`, `metrics.json`, and `metadata.json`. Inspect `by_task` and `one_step_by_transition` (legal move, wall collision, boundary collision). A category absent from the sampled maps is omitted; do not report it as measured. Use a larger development sample if a required category is missing.

These probes deliberately use **no learned slots**, with identical prompt formats for both models, to separate perception and basic rule execution. The pretrained mode uses zero-initialized LoRA updates and no slot embeddings. The adapted model still uses its learned LoRA weights. These are auxiliary diagnostics, not a replacement for the official one-step prompt (which uses slot 1) or the four-step A/B/C scores. The `majority_letter_accuracy` field is a simple control, not proof of visual understanding.

### 3. Check whether A can fit eight critical-wall pairs

After extracting `data/train-v1` (needed to exclude earlier layouts), start a new diagnostic run:

```sh
python -m src.reasonspace.paired.v2_pilot --project . --condition A_answer \
  --output outputs/diagnostics/A-eight-pairs \
  --n-train 8 --n-hold 64 --epochs 50 --seed 120789 \
  --batch-size 1 --lr 0.0002 --dtype bfloat16 --gradient-checkpointing
```

If reusing the historical 32-map diagnostic exclusions, append `--exclude-metadata outputs/release/diag32-metadata.json` to every invocation, using the extraction command above. Record the exact exclusion set. This eight-pair run is a new diagnostic, not a reproduction of either historical round. Changing batch size also changes the update budget; do not compare it as a controlled method improvement.

Read `progress.json` under `groups.A_answer.epochs`. Each epoch records:

- `accuracy`: online minibatch accuracy during training;
- `train_accuracy`: training-set view accuracy after the epoch;
- `train_pairs_correct` and `train_pairs_total`: pairs with both answers correct after the epoch;
- `answer_loss`, `aux_loss`, and optimizer update count.

Look for a falling loss and near-complete fitting of the eight training pairs before scaling up. Poor held-out scores despite training fit suggest a different problem from failure to fit the training maps. This is an engineering diagnostic, not an acceptance threshold for the final report.

### 4. Resume after an interruption

Repeat exactly the same paired command with `--resume`. The runner saves `A_answer/training-state.pt` after every completed epoch (weights, optimizer, epoch history, and random states). Work in an interrupted partial epoch is replayed from the last completed epoch. `weights.pt` remains the final inference checkpoint. Do not delete `training-state.pt` while a run is in progress.

Resume checks the generated manifests, all training/held-out frames, official evaluation inputs, saved row snapshot, and base configuration before skipping any completed group. Changed inputs or settings cause an error instead of mixing experiments. Historical paired outputs do not contain the new resume state; keep them for analysis and use a new output directory for this runner.

To probe the newly fitted paired A with the same development questions:

```sh
python -m src.reasonspace.evaluation.diagnose_a --device cuda \
  --paired-checkpoint outputs/diagnostics/A-eight-pairs/A_answer/weights.pt \
  --data-dir data/pilot-dev-v0 --families 30 --seed 4776 --batch-size 1 \
  --output-dir outputs/diagnostics/fitted-A
```

Do not use the final confirmation split to select prompts, learning rates, sample counts, or epochs. First diagnose A; then freeze the setup and run the matched A/B/C comparison.
