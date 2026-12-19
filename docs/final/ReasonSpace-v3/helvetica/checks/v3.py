"""Reconstruct figure inputs from local saved predictions. No model or network access."""
from pathlib import Path
import csv, json
from collections import Counter

root = Path(__file__).resolve().parent
base = root / 'evidence/experiments/noema'
debug = base/'debug'
def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))

def cell(x):
    return '%d%d' % tuple(x)

def walk(start, actions, walls=()):
    p = list(map(int,start))
    track = [cell(p)]
    for action in actions:
        d = dict(left=(0,-1),right=(0,1),up=(-1,0),down=(1,0))[action]
        q = [max(1,min(6,a+b)) for a,b in zip(p,d)]
        if q not in walls:
            p = q
        track.append(cell(p))
    return track

def validation():
    with (base/'paired.csv').open() as f:
        data = list(csv.DictReader(f))
    assert len({r['id'] for r in data}) == len(data) == 200
    counts = Counter()
    for row in data:
        events = row['true_events'].split()
        if 'wall' not in events:
            continue
        i = events.index('wall')
        gold,d,r = (row[k].split() for k in ['truth','D_pos','R_free'])
        if i == 0 or not gold[:i] == d[:i] == r[:i]:
            continue
        counts['total'] += 1
        counts['D'] += d[i] == gold[i]
        counts['R'] += r[i] == gold[i]
        assert r[i] in [gold[i],walk(gold[i-1],[row['actions'].split()[i]])[-1]]
        if row['id']=='val-4step-00065':
            sample = row
            assert i==2 and d==gold==['64','54','54','54'] and r==['64','54','53','52']
    assert counts == dict(D=57,R=5,total=58)
    raw = next(x for x in rows(root/'maps.jsonl') if x['family_id']==sample['id'])
    assert walk(raw['start'],sample['actions'].split(),raw['walls'])[1:]==sample['truth'].split()
    return raw,counts

def matched():
    groups = [g for g in rows(debug/'groups.jsonl') if g.get('matched')]
    assert len(groups)==len({g['group'] for g in groups})==54
    labels = {(x['group_id'],x['view']):x for x in rows(root/'labels.jsonl')}
    natural = {x['id']:x['pred']['states'] for x in rows(root/'R.jsonl')}
    counts = {m:Counter() for m in ['D','R','Rule']}
    extra = Counter()
    for g in groups:
        key,k = g['group'],g['k']
        b,o = [labels[key,v] for v in ('B','O1')]
        assert b['start']==o['start'] and b['actions']==o['actions']==g['actions']
        assert o['walls']==g['walls'] and b['t']==o['t']==k
        for x in (b,o):
            assert walk(x['start'],g['actions'],x['walls'])[1:]==list(map(cell,x['positions']))
            assert cell(x['positions'][-1])==g['gold'][x['view']]
            assert natural[x['sample_id']][-1]==g['pred']['R'][x['view']]
        arms = ['control','shift']
        targets = g['targets']
        for a in arms:
            path = targets[a]
            assert path==walk(path[0],g['actions'][k:],o['walls'])==walk(path[0],g['actions'][k:])
        for m in counts:
            guess = walk(b['start'],g['actions'])[-1]
            pair = all((guess if m=='Rule' else g['pred'][m][v])==g['gold'][v] for v in ('B','O1'))
            follow = all((walk(targets[a][0],g['actions'][k:])[-1] if m=='Rule' else
                          g['edit'][m][a]['final'])==targets[a][-1] for a in arms)
            counts[m][pair,follow]+=1
            if m=='R' and follow and not pair:
                left,right = [natural[x['sample_id']] for x in (b,o)]
                extra['wall'] += left[k-1]==cell(b['q'])
                extra['open'] += left==right==list(map(cell,o['positions']))
                extra['suffix'] += all(g['edit'][m][a]['states'][k:]==targets[a][1:] for a in arms)
        if key=='debug-0000':
            assert k==2 and b['start']==[5,4] and g['actions']==['up','left','right','up']
            assert targets['shift']==['44','45','35'] and targets['control']==['43','44','34']
            assert set(map(tuple,b['walls']))-set(map(tuple,o['walls']))=={(4,3)}
            example = g,b,o
    assert extra==dict(wall=42,open=37,suffix=46)
    assert counts['R']=={(True,True):4,(False,True):46,(False,False):4}
    assert counts['D'][True,True]==counts['Rule'][False,True]==54
    print('Matched counts (natural, supplied)',counts,'R post hoc',extra)
    return example, {m:(c[True,False]+c[True,True],c[False,True]+c[True,True]) for m,c in counts.items()}

if __name__=='__main__':
    print(validation())
    print(matched()[1])

def supervision():
    groups={}
    for x in rows(root/'confirm.jsonl'):
        groups.setdefault(x['group_id'],{})[x['view']]=x
    assert len(groups)==1600 and all(set(g)=={'B','O1'} for g in groups.values())
    counts=Counter()
    for g in groups.values():
        def pair(m,head=False):
            return all(x[m][0][x['t']-1]==x['positions'][x['t']-1] if head else
                       x[m][1]==x['positions'][-1] for x in g.values())
        for m in ('C1','C2','A'):
            counts[m,'end']+=pair(m)
            if m!='A': counts[m,'head']+=pair(m,True)
        counts['gain']+=pair('C2',True) and not pair('C1',True)
        counts['loss']+=pair('C1',True) and not pair('C2',True)
        if g['B']['t']==4: counts[pair('C2',True),pair('C2')]+=1
    assert list(counts[m,'end'] for m in ('C1','C2','A'))==[281,249,286]
    assert [counts['C1','head'],counts['C2','head'],counts['gain'],counts['loss']]==[18,154,152,16]
    assert [counts[a,b] for a in (True,False) for b in (True,False)]==[4,8,38,350]
    print('4A',counts)
if __name__=='__main__':
    supervision()

def choices():
    from fractions import Fraction
    hits=0
    expected=Fraction(0)
    data=rows(root/'test.jsonl')
    assert len(data)==200
    for x in data:
        end=list(map(int,walk(x['start'],x['actions'])[-1]))
        gold=x['positions'][-1]
        hits+=end==gold
        assert x['choices'][x['answer_index']]==gold
        dist=[sum(abs(a-b) for a,b in zip(end,c)) for c in x['choices']]
        if dist[x['answer_index']]==min(dist):
            expected+=Fraction(1,dist.count(min(dist)))
    percent=float(100*expected/len(data))
    assert hits==100 and round(percent,2)==83.54
    print('Wall-blind MCQ',hits,percent)
if __name__=='__main__':
    choices()
