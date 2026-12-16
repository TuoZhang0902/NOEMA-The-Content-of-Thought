"""C's own head vs matched probes at the fixed selected and final checkpoints."""
import hashlib
import io
import json
import tarfile

import torch
from torch.nn.functional import cross_entropy, linear, normalize, one_hot
from experiments.diagnostics.target_probe.probe import ROOT, ARCHIVE
from experiments.diagnostics.predicted_probe.score import decode


def read(split, epoch, ck, digest):
    raw = (ROOT/f'data/train-v2/{split}.jsonl').read_bytes()
    key = 'manifest_sha256' if split=='train' else 'val_manifest_sha256'
    assert hashlib.sha256(raw).hexdigest() == ck['spec'][key]
    rows = [json.loads(line) for line in raw.splitlines()]
    folder = ROOT / f'outputs/1d/C-{epoch}-{split}'
    if epoch == 2 and split == 'train':
        folder = ROOT/'outputs/1c/C'
    blocks = []
    for i in range(0,len(rows),40):
        p = torch.load(folder/f'{i:04d}.pt',map_location='cpu',weights_only=True)
        assert p['ids']==[r['family_id'] for r in rows[i:i+40]]
        assert (p['checkpoint'],p['device'],p['batch'])==(digest,'mps',8)
        blocks.append(p['h'])
    h = torch.cat(blocks)
    assert h.isfinite().all() and h.shape==(len(rows),4,2048)
    labels = torch.tensor([[6*(a-1)+b-1 for a,b in r['positions']] for r in rows])
    weights = ck['weights']
    logits = linear(h,weights['aux_head.weight'],weights['aux_head.bias'])
    return normalize(h.double(),dim=-1), labels, logits


def stats(pred,y):
    ok = pred==y
    return dict(correct=int(ok.sum()),total=ok.numel(),steps=ok.sum(0).tolist(),
                trajectories=int(ok.all(1).sum()))


def validation(x,y,v):
    # Same ridge convention as 1C, fitted on all training maps.
    a = x.flatten(0,1)
    z = one_hot(y.flatten(),36).double()
    mean, bias = a.mean(0), z.mean(0)
    a = a-mean
    gram = a.T @ a
    gram.diagonal().add_(gram.diagonal().mean().item())
    w = torch.linalg.solve(gram,a.T @ (z-bias))
    return ((v-mean) @ w+bias).argmax(-1)


def main():
    torch.set_num_threads(4)
    results = {}
    history = json.loads((ROOT/'experiments/core/C_n2000_e5_cosine/progress.json').read_text())['epochs']
    with tarfile.open(ARCHIVE) as archive:
        for epoch,name in [(2,'best'),(5,'last')]:
            raw = archive.extractfile(f'experiments/C_n2000_e5_cosine/{name}.pt').read()
            digest = hashlib.sha256(raw).hexdigest()
            ck = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            assert (ck['epoch']==2 if epoch==2 else ck['step']==2500)
            x,y,l = read('train',epoch,ck,digest)
            v,t,q = read('val',epoch,ck,digest)
            result = dict(checkpoint=digest,answer_val=history[epoch-1]['val_accuracy'],
                          answer_val_ce=history[epoch-1]['val_loss'])
            for tag,logits,labels in [('train',l,y),('val',q,t)]:
                result[tag] = dict(native=stats(logits.argmax(-1),labels),
                    native_ce=cross_entropy(logits.flatten(0,1),labels.flatten()).item())
            result['train']['shared'] = stats(decode(x,y)[0],y)
            result['val']['shared'] = stats(validation(x,y,v),t)
            train_preds, val_preds = [], []
            for i in range(4):
                a,b = x[:,i:i+1],y[:,i:i+1]
                train_preds.append(decode(a,b)[0])
                val_preds.append(validation(a,b,v[:,i:i+1]))
            result['train']['separate'] = stats(torch.cat(train_preds,1),y)
            result['val']['separate'] = stats(torch.cat(val_preds,1),t)
            results[epoch] = result
    assert [results[2]['train'][k]['correct'] for k in ('native','shared','separate')]==[350,1567,2123]
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
