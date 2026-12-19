"""Descriptive follow-up from frozen records. No fitting or inference."""
import json,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'checks'))
from v3 import root, debug, rows, cell, walk, base

def endpoint_check():
    labels={(r['group_id'],r['view']):r for r in rows(root/'labels.jsonl')}
    nat={r['id']:r['pred']['states'] for r in rows(root/'R.jsonl')}
    groups=[g for g in rows(debug/'groups.jsonl') if g.get('matched')]
    assert len(groups)==54
    endpoint=set()
    step=set()
    for g in groups:
        key=g['group']
        maps=[labels[key,v] for v in ('B','O1')]
        i=g['k']-1
        pred=[nat[x['sample_id']] for x in maps]
        gold=[list(map(cell,x['positions'])) for x in maps]
        if all(p[-1]==q[-1] for p,q in zip(pred,gold)): endpoint.add(key)
        if all(p[i]==q[i] for p,q in zip(pred,gold)): step.add(key)
        if key=='debug-0049':
            assert i==1 and pred==[['35','34','24','24'],['35','34','24','23']]
            assert gold[0]==['35','35','25','24'] and gold[1]==pred[1]
            assert maps[0]['q']==[3,4] and [3,4] in maps[0]['walls']
            assert walk('24',g['actions'][-1:],maps[0]['walls'])==['24','23']
    assert len(endpoint)==4 and len(step)==3 and endpoint-step=={'debug-0049'}
    print('Matched R, both correct at critical step',sorted(step),'endpoint only',endpoint-step)

def contrasts():
    # Saved 4A supplement, paired bootstrap intervals (not recomputed).
    intervals=json.loads((root/'intervals.json').read_text())
    if os.environ.get('REASONSPACE_SUPPLEMENT'):
        original=Path(os.environ['REASONSPACE_SUPPLEMENT'])
        source=json.loads(original.read_text())['contrasts']
        assert all(source[key]==row for key,row in intervals.items())
        print('Intervals agree with supplement.json')
    grouped={}
    for x in rows(root/'confirm.jsonl'):
        grouped.setdefault(x['group_id'],{})[x['view']]=x
    assert len(grouped)==1600 and all(set(g)=={'B','O1'} for g in grouped.values())
    for key,d in intervals.items():
        contrast,measure=key.split('.')
        def correct(x,m):
            t=x['t']-1
            return x[m][0][t]==x['positions'][t] if measure=='J' else x[m][1]==x['positions'][-1]
        pairs=[tuple(all(correct(x,m) for x in g.values()) for m in contrast.split('-')) for g in grouped.values()]
        assert (pairs.count((True,False)),pairs.count((False,True)))==(d['gains'],d['losses'])
        a,b=map(sum,zip(*pairs))
        assert (a-b)/16==d['delta'] and d['unit']=='pp'
        yield measure,contrast.split('-')[1],b,a,d['delta'],d['ci95']

def architecture():
    r=next(x for x in rows(base/'validation.jsonl') if x['epoch']==5 and x['id']=='val-4step-00065')
    assert 'Step 3\nCandidate: 53\nWall: Yes\nPos: 54' in r['text'] and r['free'][1:3]==['54','53']

if __name__=='__main__':
    endpoint_check()
    print(list(contrasts()))
    architecture()
