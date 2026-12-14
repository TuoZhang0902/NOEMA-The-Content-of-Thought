# Experiment 3 · Answer format and intermediate supervision

Protocol frozen before GPU training, December 13, 2026. Compare A (endpoint), B (endpoint plus pooled visual targets) and C (endpoint plus four position labels) across MCQ and direct coordinates. Historical MCQ best checkpoints from afc3db1 are rescored on the same GPU as the three new models. No checkpoint selection on paired results.

## Endpoint and controls

The primary comparison is the change in C minus A pair accuracy from MCQ to coordinates. B minus A and C minus B are additional contrasts. Each of the 120 fresh families contributes one binary outcome per model, requiring correct endpoints on both original and relevant views. Resample whole families jointly across all six models 10,000 times for descriptive percentile intervals. Count answer changes under relevant, irrelevant and palette edits separately. Predictions use zero-based row-major IDs in the export. One seed limits generalization across training runs. Changing the choices, output distribution and loss together cannot isolate a causal effect of choice availability.

The new families exclude train-v2, reserved layouts and Experiment 2 layouts by wall hash. One no-wall endpoint is correct per relevant pair. The endpoints differ and all four options remain open. There are 480 views, balanced by correct letter. See design.json for the fixed manifest. No training on these families.

## Training

Use train-v2 (2000 train, 200 validation), seed 4776, 5 epochs, 2500 updates per group, identical backbone revision, LoRA, optimizer, cosine schedule and auxiliary weights. The original image and four interleaved move slots precede the coordinate question. No choices are rendered. Predict two digits such as 34 for row 3 column 4, each constrained to 1–6 using frozen vocabulary rows. This is constrained autoregressive prediction. The supervised loss averages two digit cross-entropies using the true row for the second digit. Select minimum validation digit loss. Exact match always uses the predicted row then predicted column. Online teacher-forced training accuracy is diagnostic only. Training-set monitoring uses batch 8, validation batch 1 and paired evaluation batch 8. Validate the B cache against the historical bytes and the training code's encoder and frame fingerprint. A mismatch in the latter triggers rebuilding a private copy.

## Run

On the original VM, extract the bundle under home. Requires the original repository .venv, cached pinned Qwen model, train-v2 and ~/NOEMA_ABC_final.tar.gz. Set NOEMA_DATA to the dataset directory if outside the detected locations.

```bash
cd ~/NOEMA-3
bash run.sh smoke
bash run.sh full
```

Smoke uses four train and four validation examples, one update per group, in an isolated temporary directory. Full resumes last.pt when present. Keep the same working directory for resume. Do not start a second process while one is active. Download NOEMA-3-results.tar.gz after DONE. It includes selected adapters, metrics and predictions. Keep weights private.

To rebuild from the original local repository, run python -m experiments.core.coordinate.package with the original frozen outputs/exp3/fresh present. fresh.py records the generating recipe and requires the original data and previous wall pairs. Use the supplied frozen images for exact pixel reproducibility. From the extracted bundle, python check.py DATA_DIR [LOCAL_QWEN_SNAPSHOT] tests tiny CPU training, resume, greedy inference, label isolation, MCQ compatibility and synthetic paired scoring. python preflight.py DATA_DIR ARCHIVE verifies data and checkpoints without training.
