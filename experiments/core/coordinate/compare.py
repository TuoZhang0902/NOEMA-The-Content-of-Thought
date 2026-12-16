"""Score all six selected checkpoints on the same held-out families."""
import gc, io, json, tarfile
from pathlib import Path
import numpy as np
import torch
from src import dataset, evaluate, train
from src.coords import class_index


def summarize(records):
    order = ['original','relevant','irrelevant','appearance']
    pairs = {}
    summary = {}
    for name,rows in records.items():
        assert len(rows)==480
        assert [(r['family_id'],r['variant']) for r in rows]==[(f'fresh-{i:03}',v) for i in range(120) for v in order]
        pred = np.array([r['pred_cell'] for r in rows]).reshape(120,4)
        gold = np.array([r['gold_cell'] for r in rows]).reshape(120,4)
        assert (gold[:,0]!=gold[:,1]).all() and (gold[:,2:]==gold[:,:1]).all()
        assert ((0<=pred)&(pred<36)).all()
        if name=='mcq_A':
            reference=gold
        assert np.array_equal(reference,gold)
        ok = pred==gold
        pairs[name] = ok[:,:2].all(1).astype(float)
        summary[name] = dict(both=int(pairs[name].sum()),correct_by_view=ok.sum(0).tolist(),
                             switches=(pred[:,1:]!=pred[:,:1]).sum(0).tolist())
    rng = np.random.default_rng(47761214)
    sample = rng.integers(0,120,(10000,120))
    for contrast,top,base in [('C-A','C','A'),('B-A','B','A'),('C-B','C','B')]:
        mcq = pairs['mcq_'+top]-pairs['mcq_'+base]
        digits = pairs['digits_'+top]-pairs['digits_'+base]
        for label,delta in [('mcq',mcq),('digits',digits),('interaction',digits-mcq)]:
            summary[label+'_'+contrast] = dict(pp=float(delta.mean()*100),
                ci95_pp=np.percentile(delta[sample].mean(1)*100,[2.5,97.5]).tolist())
    return summary


def score(mode,group):
    if mode=='mcq':
        with tarfile.open(Path.home()/'NOEMA_ABC_final.tar.gz') as arc:
            raw = arc.extractfile(f'experiments/{group}_n2000_e5_cosine/best.pt').read()
        ck = torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        assert ck['epoch']==2
    else:
        ck = torch.load(Path('runs')/group/'best.pt',map_location='cpu',weights_only=True)
        progress=json.loads((Path('runs')/group/'progress.json').read_text())
        assert progress['status']=='complete' and progress['step']==2500
        assert ck['epoch']==min(progress['epochs'],key=lambda r:r['val_loss'])['epoch']
    assert ck['spec']['condition'].startswith(group+'_')
    assert ck['spec'].get('answer_format','mcq')==mode
    model,proc = train.build_model(ck['spec'],torch.device('cuda'))
    train.restore_weights(model,ck['weights'])
    root=Path('fresh')
    rows=dataset.load_training_rows(root,'C_position',manifest='pairs.jsonl')
    if mode=='mcq':
        predictions,_=evaluate.score_rows(model,proc,root,rows,8,'cuda')
    else:
        predictions,_=evaluate.coordinate_scores(model,proc,root,rows,8,'cuda',False)
    records=[]
    for r,p in zip(rows,predictions,strict=True):
        pred=p['prediction_index']
        if mode=='mcq':
            pred=class_index(r['input']['choices'][pred])
        gold=class_index(r['target']['positions'][-1])
        assert (pred==gold)==p['correct']
        records.append(dict(family_id=r['family_id'],variant=r['variant'],epoch=ck['epoch'],
                            pred_cell=pred,gold_cell=gold))
    return records


if __name__=='__main__':
    results={}
    for mode in ('mcq','digits'):
        for g in 'ABC':
            results[f'{mode}_{g}']=score(mode,g)
            gc.collect()
            torch.cuda.empty_cache()
    summary=summarize(results)
    train.dump_json(Path('runs/predictions.json'),results)
    train.dump_json(Path('runs/summary.json'),summary)
    print(json.dumps(summary,indent=2))
