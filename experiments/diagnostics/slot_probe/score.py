"""Matched layer-18 probes. Labels and the C head enter only after extraction."""
import hashlib
import io
import json
import sys
import tarfile

import torch
from torch.nn.functional import linear, normalize
from experiments.diagnostics.target_probe.probe import ARCHIVE, ROOT, SEED
from experiments.diagnostics.predicted_probe.score import decode, metrics


def load_features(group, ids, manifest):
    folder = ROOT / ('outputs/1b/features' if group == 'B' else f'outputs/1c/{group}')
    with tarfile.open(ARCHIVE) as archive:
        raw = archive.extractfile(f'experiments/{group}_n2000_e5_cosine/best.pt').read()
    digest = hashlib.sha256(raw).hexdigest()
    ck = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    assert ck['epoch'] == 2 and ck['spec']['manifest_sha256'] == manifest
    blocks = []
    for i in range(0,2000,40):
        p = torch.load(folder/f'{i:04d}.pt',map_location='cpu',weights_only=True)
        assert p['checkpoint'] == digest and p['ids'] == ids[i:i+40]
        assert p['device'] == 'mps' and p['batch'] == 8
        assert p['h'].shape == (40,4,2048) and p['h'].isfinite().all()
        blocks.append(p['h'])
    return torch.cat(blocks), digest, ck['weights']


def main(groups):
    torch.set_num_threads(4)
    raw = (ROOT/'data/train-v2/train.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    ids = [r['family_id'] for r in rows]
    assert len(set(ids)) == len(rows) == 2000
    cells = torch.tensor([[r['start'],*r['positions']] for r in rows])
    labels = (cells[...,0]-1)*6+cells[...,1]-1
    y, prev = labels[:,1:], labels[:,:-1]
    start = labels[:,:1].expand_as(y)
    free = start.clone()
    shifts = dict(up=(-1,0), down=(1,0), left=(0,-1), right=(0,1))
    for i,r in enumerate(rows):
        a,b = r['start']
        for j,m in enumerate(r['actions']):
            da,db = shifts[m]
            a,b = max(1,min(6,a+da)), max(1,min(6,b+db))
            free[i,j] = 6*(a-1)+b-1
    manifest = hashlib.sha256(raw).hexdigest()
    result = dict(manifest=manifest, seed=SEED, torch=str(torch.__version__))
    hits = {}
    for group in groups:
        h, digest, weights = load_features(group, ids, manifest)
        x = normalize(h.double(),dim=-1)
        cur, control, _ = decode(x,y)
        init, init_control, _ = decode(x,start)
        hits[group] = (cur==y).double().mean(1)
        away = y!=start
        entry = dict(checkpoint=digest, current=metrics(cur,y,prev,start,free),
                     start_correct=int((init==start).sum()),
                     start_steps=(init==start).sum(0).tolist(),
                     start_away=int((init[away]==start[away]).sum()),
                     shuffled_current=int((control==y).sum()),
                     shuffled_start=int((init_control==start).sum()))
        if group == 'B':
            ref = json.loads((ROOT/'experiments/diagnostics/predicted_probe/results.json').read_text())['slot']
            assert all(ref[k]==v for k,v in entry['current'].items())
            assert entry['start_correct']==ref['exploratory']['start_label_correct']
        if group == 'C':
            logits = linear(h,weights['aux_head.weight'],weights['aux_head.bias'])
            entry['native_head'] = metrics(logits.argmax(-1),y,prev,start,free)
        # Sensitivity to readout choice. Keep shared, fixed ridge as primary.
        step = torch.cat([decode(x[:,j:j+1],y[:,j:j+1])[0] for j in range(4)],1)
        entry['separate_steps'] = metrics(step,y,prev,start,free)
        entry['ridge_sensitivity_correct'] = {
            str(scale):int((decode(x,y,ridge_scale=scale)[0]==y).sum())
            for scale in (0.1,10.)}
        result[group] = entry
    if set(groups)==set('ABC'):
        rng = torch.Generator().manual_seed(SEED)
        idx = torch.randint(2000,(5000,2000),generator=rng)
        for a,b in ('BA','CA','CB'):
            delta = 100*(hits[a]-hits[b])
            interval = torch.quantile(delta[idx].mean(1),torch.tensor([.025,.975],dtype=delta.dtype))
            result[f'{a}-{b}_pp'] = [delta.mean().item(),*interval.tolist()]
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'ABC')
