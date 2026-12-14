"""Frozen B inference. Run as a module from the repository root."""
import argparse
import hashlib
import io
import tarfile
import time
from pathlib import Path

import torch
from transformers import Qwen2_5_VLForConditionalGeneration
from src.dataset import load_training_rows, collate_inputs, prepare_processor
from src.model import TrainingModel, load_image_processor
from src.train import restore_weights, DEFAULT_REVISION
from experiments.diagnostics.target_probe.probe import ARCHIVE, ROOT

DATA = ROOT / 'data/train-v2'
OUT = ROOT / 'outputs/1b'


def setup(snapshot, device, group="B", *, last=False, full=False):
    filename = "last.pt" if last else "best.pt"
    with tarfile.open(ARCHIVE) as archive:
        buf = archive.extractfile(f'experiments/{group}_n2000_e5_cosine/{filename}').read()
    ck = torch.load(io.BytesIO(buf), weights_only=True, map_location='cpu')
    s = ck['spec']
    expected = {'A': 'A_answer', 'B': 'B_visual', 'C': 'C_position'}
    assert s['condition'] == expected[group]
    if last:
        assert ck['step'] == 2500 and s['planned_steps'] == 2500
    else:
        assert ck['epoch'] == 2
    if group == 'B':
        assert s['visual_target'] == 'pooled'
    assert s['base']['revision'] == DEFAULT_REVISION == snapshot.name
    assert s['manifest_sha256'] == hashlib.sha256((DATA/'train.jsonl').read_bytes()).hexdigest()
    processor = load_image_processor(snapshot)
    slots, answers = prepare_processor(processor)
    raw = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        snapshot, dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True)
    raw.config.use_cache = False
    model = TrainingModel(raw, s['condition'], slots, answers, rank=s['rank'],
                          alpha=s['alpha'], lora_targets=s['lora_targets'])
    restore_weights(model, ck['weights'])
    assert model.middle_block == 18
    # The recorded residual precedes layers 19-36. Never use logits after truncation.
    if not full:
        del raw.model.language_model.layers[18:]
    return processor, model.eval().to(device), hashlib.sha256(buf).hexdigest()


@torch.inference_mode()
def encode(model, proc, rows, device):
    inputs = {k:v.to(device) for k,v in collate_inputs(proc, DATA, rows).items()}
    states = model(inputs, return_slot_states=True)['slot_states'].float().cpu()
    assert states.shape == (len(rows),4,2048) and states.isfinite().all()
    return states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--limit', type=int, default=2000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    rows = load_training_rows(DATA, 'B_visual', manifest='train.jsonl')
    proc, model, digest = setup(args.snapshot, args.device)
    head = model.aux_head.cpu()
    dest = OUT / ('features' if args.limit == 2000 else 'smoke')
    dest.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    for lo in range(0,args.limit,40):
        block = rows[lo:min(lo+40,args.limit)]
        file = dest / f'{lo:04d}.pt'
        if file.exists():
            continue
        h = torch.cat([encode(model, proc, block[j:j+args.batch], args.device)
                       for j in range(0,len(block),args.batch)])
        if lo == 0:
            single = encode(model, proc, block[:1], args.device)
            sim = torch.cosine_similarity(single, h[:1], dim=-1)
            print('single/batch cosine', sim.tolist(), flush=True)
            assert sim.min() > 0.98
        with torch.no_grad():
            pred = head(h)
        assert pred.isfinite().all()
        torch.save(dict(h=h, pred=pred, ids=[r['family_id'] for r in block],
                        checkpoint=digest, device=args.device, batch=args.batch),
                   file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
        print(lo+len(block), 'maps', round(time.monotonic()-start,1),'s',flush=True)


if __name__ == '__main__':
    main()
