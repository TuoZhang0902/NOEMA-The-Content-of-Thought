"""Experiment 1C. Match the cached B extraction using A and C best.pt."""
from pathlib import Path
import sys
import time

import torch
from experiments.diagnostics.predicted_probe.extract import setup, encode, load_training_rows, DATA, ROOT

OUT = ROOT / 'outputs/1c'


def run(group, snapshot, *, last=False, split='train'):
    rows = load_training_rows(DATA, 'A_answer', manifest=f'{split}.jsonl')
    assert len(rows) == (2000 if split == 'train' else 200)
    proc, model, digest = setup(snapshot, 'mps', group, last=last)
    dest = OUT / group
    if last or split != 'train':
        epoch = 5 if last else 2
        dest = ROOT / 'outputs/1d' / f'{group}-{epoch}-{split}'
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for lo in range(0, len(rows), 40):
        block = rows[lo:lo+40]
        path = dest / f'{lo:04d}.pt'
        meta = dict(ids=[r['family_id'] for r in block], checkpoint=digest,
                    device='mps', batch=8)
        if path.exists():
            saved = torch.load(path, weights_only=True, map_location='cpu')
            assert all(saved[k] == v for k, v in meta.items())
            continue
        h = torch.cat([encode(model, proc, block[i:i+8], 'mps') for i in range(0,40,8)])
        if lo == 0:
            single = encode(model, proc, block[:1], 'mps')
            cosine = torch.cosine_similarity(single, h[:1], dim=-1)
            print(group, 'single/batch', cosine.tolist(), flush=True)
            assert cosine.min() > 0.98
        torch.save(dict(h=h, **meta), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
        print(group, lo+40, round(time.monotonic()-start,1), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    for group in 'AC':
        run(group, Path(sys.argv[1]))
        torch.mps.empty_cache()
