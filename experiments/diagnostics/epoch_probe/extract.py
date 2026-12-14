"""Reuse epoch 2 train slots. Add C epoch 5 and both validation passes."""
from pathlib import Path
import sys

import torch
from experiments.diagnostics.slot_probe.extract import run

if __name__ == '__main__':
    torch.set_num_threads(4)
    for last, split in [(True,'train'), (True,'val'), (False,'val')]:
        print('C', 'last' if last else 'best', split, flush=True)
        run('C',Path(sys.argv[1]),last=last,split=split)
        torch.mps.empty_cache()
