# Planned visual-grid implementation

The agreed experiment is specified in [the experiment plan](../docs/experiment_plan.md). This folder does **not** yet contain a visual simulator, VLM trainer, or evaluation runner.

Implement `grid.py`, `render.py`, `dataset.py`, `model.py`, `targets.py`, `train.py`, `evaluate.py`, and `analyze.py` in that order, following the contracts and checks in the [experiment plan](../docs/experiment_plan.md#planned-modules).

The existing `adapters/jev_client.py` is a historical API connectivity example. It is not an A/B/C implementation and is not a required dependency of the visual experiment. It reads a credential and contacts a service when executed; offline simulator tests must not import it.

All A/B/C conditions have four slots. Only the initial image enters the decoder. Intermediate frames/positions are training targets, never extra answer-time inputs. Keep generation, training, evaluation, and analysis separately runnable once implemented.
