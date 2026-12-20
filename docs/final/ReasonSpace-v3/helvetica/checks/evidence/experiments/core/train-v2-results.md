# Four-move grid task on train-v2

A answered the most test questions correctly. With one training seed and 200 shared test items, the observed gaps do not establish an advantage for any condition.

| Training supervision | Validation loss at selection | Validation accuracy | Test correct | Test accuracy |
|---|---:|---:|---:|---:|
| A · Final answer | 0.6479 | 79.5% | 159/200 | 79.5% |
| B · Answer and pooled visual features | 0.7426 | 71.5% | 151/200 | 75.5% |
| C · Answer and agent position | 0.6145 | 77.5% | 154/200 | 77.0% |

## Protocol

All three runs used the [A training configuration](A_n2000_e5_cosine/README.md) at commit `afc3db1`, seed 4776, 2,000 original maps, 200 validation maps and 2,500 updates over five epochs. Replace the condition with `B_visual --visual-target pooled --aux-weight 0.1` or `C_position --aux-weight 0.1` and use separate output directories. C resumed from update 1,400 after a VM interruption. The lowest validation answer loss selected epoch 2 in every run.

Each training directory contains the configuration, epoch history and final training metrics. Each test directory contains scores from the selected checkpoint. The test covered original maps only. Wall edits and appearance changes remain untested in this comparison.

## Paired test analysis

The same 200 family IDs and answer labels were verified across runs. Counts show how often only one of the two models was correct. Two-sided exact McNemar tests use the discordant pairs and report unadjusted p-values.

| Pair | Only first correct | Only second correct | p |
|---|---:|---:|---:|
| A vs B | 17 | 9 | 0.169 |
| A vs C | 12 | 7 | 0.359 |
| B vs C | 10 | 13 | 0.678 |

## Reproduce test scoring

From the repository root with the original VM checkpoints available, choose fresh output directories.

```bash
for g in A B C; do
  python -m src.evaluate score --checkpoint "experiments/${g}_n2000_e5_cosine/best.pt" \
    --data-dir data/train-v2 --manifest test.jsonl --variants original \
    --output-dir "outputs/${g}_test_best" --device cuda --batch-size 1 || break
done
```
