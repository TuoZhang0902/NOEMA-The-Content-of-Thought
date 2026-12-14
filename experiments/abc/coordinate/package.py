"""Rebuild the uploaded source bundle without weights or train-v2."""
from pathlib import Path
import subprocess,shutil,tarfile,tempfile,json,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE='afc3db1cc173fe676862938864a19229c2dca3da'
with tempfile.TemporaryDirectory() as tmp:
    work=Path(tmp)/'NOEMA-3'
    work.mkdir()
    archive=Path(tmp)/'base.tar'
    subprocess.run(['git','archive','-o',str(archive),BASE,'src','tests/tiny_training_fixture.py','requirements.txt'],cwd=ROOT,check=True)
    with tarfile.open(archive) as f:
        f.extractall(work,filter='data')
    subprocess.run(['patch','-p1','-i',str(HERE/'digits.patch')],cwd=work,check=True)
    for name in ['check.py','compare.py','run.sh','preflight.py','mcq.json','design.json','README.md']:
        shutil.copyfile(HERE/name,work/name)
    shutil.copyfile(HERE.parent/'A_n2000_e5_cosine/run.json',work/'baseline.json')
    fresh=ROOT/'outputs/exp3/fresh'
    assert hashlib.sha256((fresh/'pairs.jsonl').read_bytes()).hexdigest()==json.loads((HERE/'design.json').read_text())['manifest']
    (work/'fresh/images').mkdir(parents=True)
    shutil.copyfile(fresh/'pairs.jsonl',work/'fresh/pairs.jsonl')
    for image in (fresh/'images').glob('*.png'):
        shutil.copyfile(image,work/'fresh/images'/image.name)
    with tarfile.open(ROOT/'outputs/NOEMA-3.tar.gz','w:gz') as out:
        for file in sorted(work.rglob('*')):
            if file.is_file() and file.suffix in {'.png','.json','.jsonl','.py','.sh','.txt','.md'}:
                out.add(file,arcname=file.relative_to(tmp))
