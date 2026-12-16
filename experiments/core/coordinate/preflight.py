from pathlib import Path
import hashlib, json, sys, tarfile
from src.train import dataset_fingerprint, file_hash
from src.dataset import load_training_rows
from src.data_tool.grid import simulate

def check(data):
    spec = json.loads(Path('baseline.json').read_text())['spec']
    for split,n,field,hash_key in [('train',2000,'manifest_sha256','dataset_sha256'),('val',200,'val_manifest_sha256','val_sha256')]:
        assert file_hash(data/f'{split}.jsonl') == spec[field]
        rows = load_training_rows(data,'C_position',manifest=f'{split}.jsonl')
        assert len(rows)==n and dataset_fingerprint(data,rows)==spec[hash_key]
        print(split,n,'matches train-v2')
    assert file_hash(Path('fresh/pairs.jsonl')) == json.loads(Path('design.json').read_text())['manifest']
    digest=hashlib.sha256()
    for img in sorted(Path('fresh/images').glob('*.png')):
        digest.update(img.read_bytes())
    assert digest.hexdigest()=='75ecea4a473d2db7d3dd64361ad4e09ff98f07cc138596b2494501d884176421'
    for path in (data/'train.jsonl',data/'val.jsonl',Path('fresh/pairs.jsonl')):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            states=simulate(tuple(r['start']),r['actions'],set(map(tuple,r['walls'])))
            assert list(states)==list(map(tuple,r['positions']))
            assert r['positions'][-1]==r['choices'][r['answer_index']]
    print('2680 trajectory checks passed')
    with tarfile.open(Path.home()/'NOEMA_ABC_final.tar.gz' if len(sys.argv)<3 else sys.argv[2]) as arc:
        for g in 'ABC':
            data_bytes = arc.extractfile(f'experiments/{g}_n2000_e5_cosine/best.pt').read()
            assert hashlib.sha256(data_bytes).hexdigest()==json.loads(Path('mcq.json').read_text())[g]
        raw=arc.extractfile('experiments/B_n2000_e5_cosine/visual-targets.pt').read()
        assert hashlib.sha256(raw).hexdigest()==json.loads(Path('mcq.json').read_text())['target_sha256']
        import torch,io
        t=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu')['targets']
        assert t.shape==(2000,4,2048) and t.isfinite().all()
        if len(sys.argv)==2:
            Path('B-cache.pt').write_bytes(raw)
    print('Three MCQ checkpoints and 8000 pooled targets verified')

if __name__=='__main__':
    check(Path(sys.argv[1]))
