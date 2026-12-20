# ReasonSpace reproduction guide

The [final report](../../docs/final/ReasonSpace-v4.9.8/ReasonSpace-v4.9.8.pdf) describes these checks in Appendix D. The script name `v3.py` matches the command printed in the report.

## Saved predictions

Run these commands from the repository root with Python 3.10 or later. They read saved records and require no model downloads or GPU.

```sh
python3 -B experiments/checks/v3.py
python3 -B experiments/checks/check_evidence.py
python3 -B experiments/checks/audit.py
python3 -B experiments/noema/verify.py
python3 -B experiments/noema/debug/verify_debug.py
```

The first script checks the 1,600 paired readouts, the 58 shared prefixes, the 54 continuation tests and the multiple-choice shortcut. The remaining scripts check the validation counts, matched trajectories, saved intervals and intervention results. The [original experiment records](../noema/) supply the common inputs. For the saved training curve, see [wall_ce.csv](../noema/wall_ce.csv).

To compare the saved Table 1 intervals against the original supplement, run

```sh
REASONSPACE_SUPPLEMENT=experiments/noema/phase1/supplement.json python3 -B experiments/checks/audit.py
```

## Appendix E

The [matched-wall experiment](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/tree/f2e329bc02f2e729bf976dd185ae8250f9f3e66d/experiments/diagnostics/matched_walls) contains the 800 paired maps, C1 and C2 predictions and the [reproduction instructions](https://github.com/TuoZhang0902/NOEMA-The-Content-of-Thought/blob/f2e329bc02f2e729bf976dd185ae8250f9f3e66d/experiments/diagnostics/matched_walls/REPRODUCE.md). Use that revision to score the pairs. Its analysis reports blocked minus open gains. Appendix E reports the reverse contrast.
