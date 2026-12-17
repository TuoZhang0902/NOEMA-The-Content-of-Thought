# Reproducing the matched wall experiment

The two models are the [C1 and C2 coordinate checkpoints](../../ablations/README.md). Both use Qwen2.5-VL-3B-Instruct at epoch five, seed 4776. Their saved training settings differ only in the weight on the position loss, 0.1 versus 0.5. This experiment reused those checkpoints without retraining. The source snapshot was [86e5201](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/tree/86e5201e65747e9653f8bff43dac853e42f619a6).

Run the first command from the repository root. All later commands start in the experiment directory. Published files live under `results/`. Generated files go under the ignored `outputs/` directory. Use fresh output paths when repeating an analysis.

```bash
cd experiments/diagnostics/matched_walls
```

## Check the scores without a GPU

Use Python 3.11 or 3.12 with NumPy. The map manifest and both prediction files are sufficient to rescore the experiment. No model or image download is necessary.

```bash
shasum -a 256 -c SHA256SUMS
mkdir -p outputs
python controlled_analysis.py --manifest data/pairs.jsonl \
  --predictions C1=results/C1/predictions.jsonl C2=results/C2/predictions.jsonl \
  --compare C1 C2 --output outputs/rescored.json
python endpoint_summary.py > outputs/endpoints.json
cmp results/summary.json outputs/rescored.json
cmp results/endpoints.json outputs/endpoints.json
```

The scorer replays the four moves, validates the paired edits and checks each prediction file against its run metadata. It resamples whole pairs 10,000 times within each edited step. Look for `comparison.results.steps_1_to_3.position_did` in [summary.json](results/summary.json). The [overall endpoint interval](results/endpoints.json) averages both views within each pair before resampling. With Matplotlib installed, `python plot_results.py` creates PNG and PDF versions of the chart in `outputs/`.

## Rebuild and audit the images

The repository includes two example images. The commands below regenerate all 1,600 images from the seed and the verified list of 3,480 previous layouts. Python 3.11.7 with Pillow 10.2.0 reproduced the original PNGs locally. Install Pillow in the active environment before running this section.

```bash
mkdir -p outputs
python build_exclusions.py --repo ../../.. --output outputs/rebuilt-layouts.txt
cmp previous-layouts.txt outputs/rebuilt-layouts.txt
python controlled_data.py --repo ../../.. --exclude previous-layouts.txt --output outputs/data
cmp data/pairs.jsonl outputs/data/pairs.jsonl
cmp data/metadata.json outputs/data/metadata.json
python verify_maps.py
python audit_pairs.py > outputs/audit.json
cmp results/audit.json outputs/audit.json
```

The metadata hashes the sorted prior layouts joined by line breaks with no final line break. The text file includes a final line break. The RGB digest covers decoded pixels. Each run also records an aggregate digest of the encoded PNGs in manifest order. PNG compression or font differences can affect image hashes. The independent audit checks these hashes, labels, counts and point estimates. The scoring script above recomputes the confidence intervals.

## Repeat inference on Linux with an NVIDIA GPU

Rebuild the images first. Use a separate Python 3.12 environment for inference. The [coordinate source](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/tag/noema-exp3) and [epoch-five weights](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/tag/noema-ablations-v1) come from the project releases. The fetch script verifies both archive hashes and downloads the pinned Qwen revision. The runner checks both checkpoint hashes, epochs and loss weights.

```bash
mkdir outputs/replication
cp -R outputs/data outputs/replication/data
cp fetch_assets.py controlled_infer.py controlled_analysis.py run.sh outputs/replication/
(
  cd outputs/replication
  python3.12 -m venv .venv
  source .venv/bin/activate
  python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
  python -m pip install transformers==5.6.0 peft==0.19.1 accelerate==1.13.0 Pillow==12.3.0 numpy==2.5.4 huggingface_hub==1.33.0
  python fetch_assets.py
  bash run.sh
)
```

The runner saves results in `outputs/replication/outputs/`. To resume an interrupted run, return to the replication directory, activate its environment and rerun `bash run.sh`. The runner requires matching metadata. The scoring step refuses to overwrite a completed summary. Predictions near a tie may vary across hardware or numerical libraries.

## Reading the files

- Each pair shares a family ID. The edited step is recorded on both views. The map generator keeps four candidate cells for compatibility, but the coordinate prompt never includes choices, answer indices or trajectories. The last-step edit can put a wall on a candidate cell, so these records are for direct coordinate prediction only.
- In each prediction, `gold` records the true four-step path and `positions` records the model's own position predictions. The separate `answer` field comes from choosing the most likely row and then the most likely column given that row.
- The original [run log](results/run.log), [hardware record](results/hardware.csv) and [environment snapshot](results/environment.txt) document the inference machine. The snapshot contains host-specific Conda paths. Use the install commands above for a fresh environment.
