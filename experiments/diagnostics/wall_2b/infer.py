"""Offline C inference. Keep runs separate by device and checkpoint."""
import hashlib
import json
from pathlib import Path
import sys
import time

import torch
from src.dataset import collate_inputs, load_training_rows
from experiments.diagnostics.predicted_probe.extract import setup, DEFAULT_REVISION
from experiments.diagnostics.wall_pairs.build import DEST

HERE = Path(__file__).resolve().parent
DESIGN = json.loads((HERE.parent/'wall_pairs/design.json').read_text())
REF = json.loads((HERE.parent/'epoch_probe/results.json').read_text())


@torch.inference_mode()
def evaluate(model, proc, rows, device):
    packed = collate_inputs(proc, DEST, rows)
    out = model({k:v.to(device) for k,v in packed.items()}, return_slot_states=True)
    choices = out['logits'].float().cpu()
    cells = model.aux_head(out['slot_states'].float().cpu())
    assert choices.shape == (len(rows),4) and cells.shape == (len(rows),4,36)
    assert choices.isfinite().all() and cells.isfinite().all()
    return [dict(family_id=r['family_id'], variant=r['variant'], choice_logits=a,
                 positions=p) for r,a,p in zip(rows,choices.tolist(),cells.argmax(-1).tolist(),strict=True)]


def run(epoch, device):
    assert hashlib.sha256((DEST/'pairs.jsonl').read_bytes()).hexdigest()==DESIGN['manifest']
    rows = load_training_rows(DEST,'A_answer',manifest='pairs.jsonl')
    assert len(rows)==480
    snapshot = DEST.parent/'1b/direct/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots'/DEFAULT_REVISION
    proc, model, digest = setup(snapshot,device,'C',last=epoch==5,full=True)
    assert digest==REF[str(epoch)]['checkpoint']
    assert len(model.backbone.model.language_model.layers)==36
    if device=="cpu":
        # Stream large frozen matrices from the original BF16 storage.
        # Only convert the matrices used by this layer to FP32 at a time.
        for module in model.modules():
            if isinstance(module, torch.nn.Embedding):
                module.register_forward_hook(lambda m, args, output: output.float())
            elif not list(module.children()) and not isinstance(module, torch.nn.Linear):
                module.float()
    model.aux_head.float().cpu()
    folder = DEST.parent/'wall_2b'/('cpu_fp32' if device=='cpu' else device)/str(epoch)
    folder.mkdir(parents=True,exist_ok=True)
    meta = dict(checkpoint=digest,manifest=DESIGN['manifest'],device=device,batch=8,torch=str(torch.__version__))
    start = time.monotonic()
    for i in range(0,480,8):
        path = folder/f'{i:04d}.json'
        if path.exists():
            saved = json.loads(path.read_text())
            assert saved['meta']==meta and len(saved['records'])==8
            continue
        records = evaluate(model,proc,rows[i:i+8],device)
        if i==0:
            print('first batch seconds',time.monotonic()-start)
            single = evaluate(model,proc,rows[:1],device)[0]
            print('single matches batch', single==records[0])
            assert single['positions']==records[0]['positions']
            assert torch.tensor(single['choice_logits']).argmax()==torch.tensor(records[0]['choice_logits']).argmax()
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(meta=meta,records=records)))
        tmp.replace(path)
        print(epoch,i+8,round(time.monotonic()-start,1))


if __name__=='__main__':
    torch.set_num_threads(8)
    from unittest.mock import patch
    from torch.nn import functional as F
    linear = F.linear

    def cpu_linear(x, weight, bias=None):
        return linear(x.float(), weight.float(), None if bias is None else bias.float())

    with patch.object(F, "linear", cpu_linear if sys.argv[1]=="cpu" else linear):
      for e in (2,5):
        run(e,sys.argv[1])
