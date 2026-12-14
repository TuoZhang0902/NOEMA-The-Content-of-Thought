"""Reproduce Experiment 1 folds and compare decoding from B's own representations."""
import json

import torch
from torch.nn.functional import normalize, one_hot
from experiments.diagnostics.target_probe.probe import ROOT, SEED, load


def decode(x, y, transfer=None, ridge_scale=1.0):
    rng = torch.Generator().manual_seed(SEED)
    folds = torch.randperm(len(y), generator=rng) % 5
    pred, shuffled, cross = [torch.full_like(y, -1) for _ in range(3)]
    for i in range(5):
        train, test = folds != i, folds == i
        a = x[train].flatten(0, 1)
        mean = a.mean(0)
        a = a - mean
        labels = y[train]
        perm = torch.randperm(len(labels), generator=rng)
        z = one_hot(torch.stack([labels, labels[perm]], dim=2), 36).double().reshape(-1,72)
        bias = z.mean(0)
        gram = a.T @ a
        gram.diagonal().add_(ridge_scale * gram.diagonal().mean().item())
        w = torch.linalg.solve(gram, a.T @ (z-bias))
        scores = (x[test]-mean) @ w + bias
        pred[test], shuffled[test] = scores.reshape(len(scores),y.shape[1],2,36).argmax(-1).unbind(-1)
        if transfer is not None:
            cross[test] = ((transfer[test]-mean) @ w[:,:36]+bias[:36]).argmax(-1)
    return pred, shuffled, cross


def metrics(pred, y, previous, start, free):
    assert pred.min() >= 0
    ok = pred == y
    def count(mask):
        return [int(mask.sum()), mask.numel()]
    return dict(correct=count(ok), steps=[count(t) for t in ok.T],
                all_four=count(ok.all(1)), moved=count(ok[y!=previous]),
                stayed=count(ok[y==previous]), away_from_start=count(ok[y!=start]),
                wall_dependent=count(ok[y!=free]), predicts_start=count(pred==start))


def main():
    torch.set_num_threads(4)
    target, y, previous, digest, key = load()
    rows = [json.loads(line) for line in (ROOT/'data/train-v2/train.jsonl').read_text().splitlines()]
    start = previous[:, :1].expand_as(y)
    free = start.clone()
    shifts = dict(up=(-1,0), down=(1,0), left=(0,-1), right=(0,1))
    for i,r in enumerate(rows):
        a,b = r['start']
        for j,m in enumerate(r['actions']):
            da,db = shifts[m]
            a,b = max(1,min(6,a+da)), max(1,min(6,b+db))
            free[i,j] = 6*(a-1)+b-1
    parts = [torch.load(p, weights_only=True, map_location='cpu') for p in
             sorted((ROOT/'outputs/1b/features').glob('*.pt'))]
    assert [k for p in parts for k in p['ids']] == [r['family_id'] for r in rows]
    assert len({(p['checkpoint'],p['device'],p['batch']) for p in parts}) == 1
    result = dict(manifest=digest, cache=key, torch=str(torch.__version__),
                  **{k:parts[0][k] for k in ('checkpoint','device','batch')})
    h, pred = [normalize(torch.cat([p[k] for p in parts]).double(),dim=-1) for k in ('h','pred')]
    assert target.shape == pred.shape == h.shape
    result['mean_cosine_loss'] = 1-(target*pred).sum(-1).mean().item()
    result['constant_loss'] = 1-target.mean((0,1)).norm().item()
    result['steps_cosine_loss'] = (1-(target*pred).sum(-1).mean(0)).tolist()
    for name,x in [('target',target),('prediction',pred),('slot',h)]:
        guess, control, cross = decode(x,y,pred if name=='target' else None)
        result[name] = metrics(guess,y,previous,start,free)
        result[name]['shuffled_correct'] = int((control==y).sum())
        if name in ('prediction','slot'):
            # Exploratory checks only. Keep the prespecified shared decoder above.
            checks = {}
            for scale in (0.1,10.0):
                alt = decode(x,y,ridge_scale=scale)[0]
                checks[f'ridge_x{scale}_correct'] = int((alt==y).sum())
            per_step = torch.cat([decode(x[:,j:j+1],y[:,j:j+1])[0] for j in range(4)],dim=1)
            checks['separate_step_probes'] = metrics(per_step,y,previous,start,free)
            start_fit = decode(x,start)[0]
            checks['start_label_correct'] = int((start_fit==start).sum())
            checks['start_label_away_correct'] = int((start_fit[y!=start]==start[y!=start]).sum())
            result[name]['exploratory'] = checks
        if name == 'target':
            assert result[name]['correct'] == [7854,8000]
            result['target_to_prediction'] = metrics(cross,y,previous,start,free)
    for name,guess in [('start',start),('ignore_walls',free)]:
        result[name] = metrics(guess,y,previous,start,free)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
