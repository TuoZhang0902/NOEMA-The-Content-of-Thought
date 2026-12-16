"""Package the final epoch for the coordinate diagnostic without altering best.pt."""
import argparse
import shutil
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=["C2", "C6"])
    args = parser.parse_args()
    name, size = {"C2": ("C2-aux05", "3B"), "C6": ("C6-7B-aux05", "7B")}[args.run]
    ck = torch.load(Path("outputs") / name / "last.pt", map_location="cpu", weights_only=True)
    spec, row = ck["spec"], ck["epoch_history"][-1]
    if (row["epoch"] != 5 or ck["step"] != 2500 or spec["aux_weight"] != 0.5
            or spec["condition"] != "C_position" or spec["answer_format"] != "digits"
            or spec["base"]["model"] != f"Qwen/Qwen2.5-VL-{size}-Instruct"):
        raise ValueError("Unexpected run or incomplete final epoch")
    out = Path("weights") / f"{args.run}-epoch5"
    src = Path("weights/coordinate-exp3/src")
    if not (src / "train.py").is_file():
        raise FileNotFoundError(src)
    out.mkdir(exist_ok=False)
    shutil.copytree(src, out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    path = out / "runs/C/best.pt"
    path.parent.mkdir(parents=True)
    torch.save(dict(spec=spec, weights=ck["weights"], epoch=5,
                    val_loss=row["val_loss"], val_accuracy=row["val_accuracy"]), path)
    print(path)


if __name__ == "__main__":
    main()
