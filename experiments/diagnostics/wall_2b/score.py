"""Verify the VM archive in memory and score matched families from the frozen manifest."""
import hashlib
import json
import math
import tarfile
from pathlib import Path

from src.coords import class_index

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / 'outputs'
PAIRS = OUT / 'wall_pairs'
ARCHIVE = OUT / 'wall_2b/NOEMA-2B-results.tar.gz'
REF = json.loads((HERE.parent/'epoch_probe/results.json').read_text())
DESIGN = json.loads((HERE.parent/'wall_pairs/design.json').read_text())


def key(row):
    return row['family_id'], row['variant']


def verify():
    assert __debug__
    raw = (PAIRS/'pairs.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DESIGN['manifest']
    rows = list(map(json.loads, raw.splitlines()))
    assert len(rows) == len(set(map(key, rows))) == 480
    for i in range(0,480,4):
        group = rows[i:i+4]
        assert len({r['family_id'] for r in group}) == 1
        assert [r['variant'] for r in group] == ['original','relevant','irrelevant','appearance']
    runs = {}
    with tarfile.open(ARCHIVE) as archive:
        expected = {f'outputs/wall_2b/cuda/{e}/{i:04}.json' for e in ('2','5') for i in range(0,480,8)}
        assert sorted(m.name for m in archive if not m.isdir()) == sorted(expected)
        for e in ('2','5'):
            records = []
            for i in range(0,480,8):
                name = f'outputs/wall_2b/cuda/{e}/{i:04}.json'
                assert archive.getmember(name).isfile()
                block = json.load(archive.extractfile(name))
                assert block['meta'] == dict(checkpoint=REF[e]['checkpoint'],manifest=DESIGN['manifest'],
                                              device='cuda',batch=8,torch='2.6.0+cu124')
                assert len(block['records']) == 8
                records.extend(block['records'])
            for r,m in zip(records,rows,strict=True):
                assert key(r)==key(m)
                assert len(r['choice_logits'])==4 and all(map(math.isfinite,r['choice_logits']))
                assert len(r['positions'])==4 and all(type(x) is int and 0<=x<36 for x in r['positions'])
            runs[e] = records
    return rows,runs


def main():
    import numpy as np
    rows,runs = verify()
    gold = np.array([r['answer_index'] for r in rows]).reshape(120,4)
    cells = np.array([[class_index(c) for c in r['positions']] for r in rows]).reshape(120,4,4)
    differs = cells[:,0]!=cells[:,1]
    assert differs.any(1).all()
    step = differs.argmax(1)
    idx = np.arange(120)
    results = dict(archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                   first_divergence=np.bincount(step,minlength=4).tolist())
    rng = np.random.default_rng(DESIGN['seed'])
    sample = rng.integers(0,120,(10000,120))

    def compare(a,b):
        gained = int((b & ~a).sum())
        lost = int((a & ~b).sum())
        n = gained+lost
        p = min(1.,2*sum(math.comb(n,k) for k in range(min(gained,lost)+1))/2**n)
        diff = b.astype(float)-a
        return dict(before=int(a.sum()),after=int(b.sum()),gained=gained,lost=lost,
                    delta_pp=float(diff.mean()*100),ci95_pp=np.percentile(100*diff[sample].mean(1),[2.5,97.5]).tolist(),
                    mcnemar_exact=p)

    def predictions(records):
        x = np.array([r['choice_logits'] for r in records]).reshape(120,4,4)
        exp = np.exp(x-x.max(-1,keepdims=True))
        prob = exp/exp.sum(-1,keepdims=True)
        pred = x.argmax(-1)
        both = (pred[:,:2]==gold[:,:2]).all(1)
        gain = prob[idx,1,gold[:,1]]-prob[idx,0,gold[:,1]]
        return pred,both,gain

    metrics = {}
    gains = {}
    for e,records in runs.items():
        pred,both,gain = predictions(records)
        gains[e] = gain
        pos = np.array([r['positions'] for r in records]).reshape(120,4,4)
        correct = pos==cells
        critical = correct[idx,:2,step]
        joint = critical.all(1)
        metrics[e] = dict(both=both,critical_both=joint,critical_switch=pos[idx,0,step]!=pos[idx,1,step])
        for j,name in enumerate(('relevant','irrelevant','appearance'),1):
            metrics[e][name] = pred[:,0]!=pred[:,j]
        results[e] = dict(correct_by_view=(pred==gold).sum(0).tolist(),
                          new_answer_gain_pp=float(100*gain.mean()),
                          correct_positions_of_1920=int(correct.sum()),
                          critical_correct_of_240=int(critical.sum()),
                          critical_both_by_step=np.bincount(step[joint],minlength=4).tolist(),
                          final_and_critical_both=int((joint & both).sum()))
    results['paired'] = {k:compare(v,metrics['5'][k]) for k,v in metrics['2'].items()}
    results['gain_delta_ci95_pp'] = np.percentile(100*(gains['5']-gains['2'])[sample].mean(1),[2.5,97.5]).tolist()
    blocks = [json.loads((PAIRS/'C'/f'{i:04}.json').read_text()) for i in range(0,480,40)]
    assert all(b['checkpoint']==REF['2']['checkpoint'] and b['manifest']==DESIGN['manifest'] for b in blocks)
    old = [r for b in blocks for r in b['records']]
    assert list(map(key,old))==list(map(key,rows))
    mps,old_both,_ = predictions(old)
    assert np.array_equal(mps.ravel(),[r['prediction_index'] for r in old])
    cuda,cuda_both,_ = predictions(runs['2'])
    results['mps_to_cuda'] = dict(changed_views=int((mps!=cuda).sum()),both=compare(old_both,cuda_both))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
