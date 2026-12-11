"""Command-line options for paired map experiments."""
import argparse
import math
from pathlib import Path

from ..training.dataset import CONDITIONS


def parse_args(argv=None, *, default_condition="A_answer", default_project=None):
    parser = argparse.ArgumentParser(description="Matched A/B/C pilot with paired training maps and spatial-delta targets.")
    parser.add_argument("--project", type=Path, default=default_project or Path("."),
                        help="Directory containing data/ (default: %(default)s)")
    parser.add_argument("--condition", choices=("all", *CONDITIONS), default=default_condition,
                        help="Train one condition or all three in the historical order (default: %(default)s).")
    parser.add_argument("--output","--out",required=True,type=Path)
    parser.add_argument("--n-train",type=int,default=128)
    parser.add_argument("--n-hold",type=int,default=64)
    parser.add_argument("--seed",type=int,default=120789)
    parser.add_argument("--width",type=int,default=32)
    parser.add_argument("--axis-labels", action="store_true")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lora-targets", default="q_proj,v_proj",
                        help="Comma-separated decoder module names for LoRA")
    parser.add_argument("--epochs",type=int,default=4)
    parser.add_argument("--batch-size",type=int,default=4)
    parser.add_argument("--lr",type=float,default=2e-4)
    parser.add_argument("--aux-weight",type=float,default=1.)
    parser.add_argument("--exclude-metadata","--prior-hashes",action="append",type=Path,default=[])
    parser.add_argument("--model", help="Override the pretrained model (also supports local CPU test fixtures)")
    parser.add_argument("--revision", help="Immutable Hub revision for --model")
    parser.add_argument("--dtype", choices=("auto", "float32", "bfloat16"), default="auto")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume",action="store_true", help="Restore the last completed epoch, optimizer, and RNG state")
    parser.add_argument("--allow-cpu",action="store_true")
    args = parser.parse_args(argv)
    args.lora_targets = [name.strip() for name in args.lora_targets.split(",")]
    if not all(args.lora_targets) or len(set(args.lora_targets)) != len(args.lora_targets):
        parser.error("--lora-targets needs distinct, nonempty module names")
    if min(args.rank,args.n_train,args.n_hold,args.epochs,args.batch_size,args.width)<1 or args.lr<=0 or args.aux_weight<=0 or not all(math.isfinite(x) for x in (args.lr,args.aux_weight)):
        parser.error("Counts and optimization settings must be positive")
    return args
