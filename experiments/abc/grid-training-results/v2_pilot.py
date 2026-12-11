"""Compatibility entry point for src.reasonspace.paired.v2_pilot."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.reasonspace.paired.v2_pilot import (
    Inputs, count, extra_hashes, forward, load_checkpoint, main, positions, run,
    save_rows, score, summarize, train_group, v2_model,
)


if __name__ == "__main__":
    main(default_condition="all", default_project=Path("/workspace/ReasonSpace_Training"))
