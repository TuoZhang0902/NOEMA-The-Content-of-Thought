# NOEMA experiments

Start with the [research summary](research-progress.md) for the question, results and limits of each comparison.

| Directory | Contents | Where to start |
| --- | --- | --- |
| noema | D/R validation, paired per-map predictions, figure and earlier wall diagnostics | [Paper results](noema/README.md) |
| core | A/B/C training histories, selected-checkpoint scores and the coordinate experiment | [Multiple-choice results](core/train-v2-results.md) · [Coordinate results](core/coordinate/RESULTS.md) |
| diagnostics | Position probes, wall edits and checkpoint comparisons | [Diagnostic index](diagnostics/diagnostics.md) |
| ablations | Coordinate checkpoints, supervision weights, model size and slot interventions | [Results and reproduction](ablations/README.md) |
| historical | Earlier grid experiments and release checksums | [Archived report](historical/grid-training-report.md) · [Release notes](historical/grid-training-results/README.md) |

## Reading the results

The original test measures accuracy on 200 individual maps. Paired tests require correct answers on both the original map and a wall edit that changes the endpoint. Experiments 2 and 3 use separate sets of 120 families. Compare answer formats within Experiment 3, where all six checkpoints saw the same families.

## Reproduction

Run repository module commands from the project root. See [the original training configuration](core/A_n2000_e5_cosine/README.md) for the multiple-choice setup. Pass the explicit best.pt file to evaluate a selected checkpoint. The coordinate run uses its own patched source and weights from the [Experiment 3 release](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/releases/tag/noema-exp3). Follow the [bundle instructions](core/coordinate/RESULTS.md#reuse).

Keep the paths inside downloaded archives unchanged. Model checkpoints, image datasets and feature caches are distributed separately. The [automated tests](../tests/) check implementation behavior.
