"""Paired wall-edit and appearance effects, at the family level."""
import json
import hashlib
import math
from pathlib import Path

import torch
from src.evaluate import summarize_predictions
from .build import DEST, VARIANTS, SEED


def paired_test(x,y):
    first = int((x & ~y).sum())
    second = int((~x & y).sum())
    n = first + second
    p = min(1.,2*sum(math.comb(n,k) for k in range(min(first,second)+1))/2**n)
    return dict(first_only=first,second_only=second,exact_two_sided_p=p)


def main():
    design = json.loads(Path(__file__).with_name('design.json').read_text())
    assert hashlib.sha256((DEST/"pairs.jsonl").read_bytes()).hexdigest()==design["manifest"]
    maps = [json.loads(line) for line in (DEST/'pairs.jsonl').read_text().splitlines()]
    assert len(maps)==480 and list(VARIANTS)==['original','relevant','irrelevant','appearance']
    summary = {}
    joint = {}
    for group in 'ABC':
        blocks = [json.loads((DEST/group/f'{i:04d}.json').read_text()) for i in range(0,480,40)]
        assert {p['manifest'] for p in blocks}=={design['manifest']}
        assert len({p['checkpoint'] for p in blocks})==1
        records = [r for p in blocks for r in p['records']]
        for r,m in zip(records,maps,strict=True):
            assert all(r[k]==m[k] for k in ('family_id','variant','answer_index'))
            assert r['correct']==(r['prediction_index']==m['answer_index'])
        prob = torch.tensor([r['choice_logits'] for r in records],dtype=torch.float64).reshape(-1,4,4).softmax(-1)
        gold = torch.tensor([r['answer_index'] for r in records]).reshape(-1,4)
        pred = prob.argmax(-1)
        ok = gold==pred
        assert (gold[:,0]!=gold[:,1]).all() and (gold[:,2:]==gold[:,0:1]).all()
        idx = torch.arange(len(gold))
        gain = prob[idx,1,gold[:,1]]-prob[idx,0,gold[:,1]]
        joint[group] = (ok[:,0]&ok[:,1]).double()
        stats = summarize_predictions(records)
        assert stats['original_and_relevant']['correct']==int(joint[group].sum())
        stats.update(checkpoint=blocks[0]['checkpoint'],mean_new_answer_probability_gain=gain.mean().item(),
                     both_controls_and_original_correct=int(ok[:,[0,2,3]].all(1).sum()),
                     all_four_correct=int(ok.all(1).sum()))
        # Exploratory behavioral checks, separate from the primary endpoint.
        free = torch.tensor([m['no_wall_index'] for m in maps]).reshape(-1,4)
        assert (free==free[:,:1]).all()
        assert (gold[:,:2]==free[:,:2]).sum(1).eq(1).all()
        changed = pred!=pred[:,:1]
        stats['exploratory'] = dict(
            no_wall_option_picks_of_240=int((pred[:,:2]==free[:,:2]).sum()),
            correct_when_no_wall_of_120=int(ok[:,:2][gold[:,:2]==free[:,:2]].sum()),
            correct_when_wall_dependent_of_120=int(ok[:,:2][gold[:,:2]!=free[:,:2]].sum()),
            relevant_vs_irrelevant_switch=paired_test(changed[:,1],changed[:,2]),
            relevant_vs_appearance_switch=paired_test(changed[:,1],changed[:,3]))
        summary[group] = stats
    rng = torch.Generator().manual_seed(SEED)
    sample = torch.randint(120,(5000,120),generator=rng)
    for a,b in ('BA','CA','CB'):
        summary[f'{a}-{b}_paired'] = paired_test(joint[a].bool(),joint[b].bool())
        delta = 100*(joint[a]-joint[b])
        ci = torch.quantile(delta[sample].mean(1),torch.tensor([.025,.975],dtype=torch.float64))
        summary[f'{a}-{b}_both_pp'] = [delta.mean().item(),*ci.tolist()]
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
