"""Evaluate the three original best checkpoints with all 36 decoder blocks."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from src.dataset import load_training_rows
from src.evaluate import score_rows
from experiments.diagnostics.predicted_probe.extract import setup
from .build import DEST

DESIGN = json.loads(Path(__file__).with_name('design.json').read_text())


def run(group, snapshot):
    assert hashlib.sha256((DEST/'pairs.jsonl').read_bytes()).hexdigest()==DESIGN['manifest']
    rows = load_training_rows(DEST,'A_answer',manifest='pairs.jsonl')
    assert len(rows)==480
    proc,model,digest = setup(snapshot,'mps',group,full=True)
    assert len(model.backbone.model.language_model.layers)==36
    folder = DEST/group
    folder.mkdir(exist_ok=True)
    start = time.monotonic()
    for i in range(0,len(rows),40):
        path = folder/f'{i:04d}.json'
        if path.exists():
            prior = json.loads(path.read_text())
            assert prior['checkpoint']==digest and prior['manifest']==DESIGN['manifest']
            continue
        records, _ = score_rows(model,proc,DEST,rows[i:i+40],8,'mps')
        assert all(r['prediction_index'] is not None for r in records)
        if i==0:
            single,_ = score_rows(model,proc,DEST,rows[:4],1,'mps')
            diff = max(abs(a-b) for u,v in zip(records,single)
                       for a,b in zip(u['choice_logits'],v['choice_logits']))
            print(group,'single vs batch max logit diff',diff,flush=True)
        path.with_suffix('.tmp').write_text(json.dumps(dict(
            checkpoint=digest,manifest=DESIGN['manifest'],records=records)))
        path.with_suffix('.tmp').replace(path)
        print(group,i+40,round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    for group in 'ABC':
        run(group,Path(sys.argv[1]))
        torch.mps.empty_cache()
