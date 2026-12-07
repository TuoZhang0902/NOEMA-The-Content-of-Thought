# Visual-grid implementation

| Implemented module | Responsibility |
| --- | --- |
| `grid.py` | Replay moves and encode cells as 36 position classes. |
| `render.py` | Render the map and agent in either development palette. |
| `dataset.py` | Generate eligible, paired development families and write PNGs and manifests. |
| `validate_pilot.py` | Independently replay trajectories and check each saved image and label. |

The [pilot handoff](../docs/data_pilot.md) includes commands, field definitions, and a worked example. The [experiment plan](../docs/experiment_plan.md#planned-modules) defines the remaining VLM, frozen-target extraction, training, scoring, and analysis modules. The historical `adapters/jev_client.py` is separate from this pipeline.
