"""Create a fixed four-view diagnostic, disjoint from train-v2 and reserved layouts."""
import hashlib
import itertools
import json
import random
from pathlib import Path

from src.data_tool.generate import draw_family, map_hash, _choices, VARIANTS
from src.data_tool.grid import simulate, render_grid

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT/'outputs/exp3/fresh'
SEED = 47761214


def generate():
    data = ROOT/'data/train-v2'
    meta = json.loads((data/'metadata.json').read_text())
    assert meta['axis_labels'] and meta['cell_size']==56
    forbidden = set(meta['reserved_extension_maps'])
    for split in ('train','val','test'):
        for line in (data/f'{split}.jsonl').read_text().splitlines():
            forbidden.add(map_hash(json.loads(line)['walls']))
    for line in (ROOT/'outputs/wall_pairs/pairs.jsonl').read_text().splitlines():
        forbidden.add(map_hash(json.loads(line)['walls']))
    rng = random.Random(SEED)
    # Balance each ordered pair of correct letters and which endpoint ignores walls.
    schedule = list(itertools.permutations(range(4),2))
    schedule = [(pair,k) for pair in schedule for k in (0,1) for _ in range(5)]
    rng.shuffle(schedule)
    rows = []
    attempts = 0
    for i,(pair,k) in enumerate(schedule):
        while True:
            attempts += 1
            assert attempts < 100000
            sample,_ = draw_family(rng,4,set())
            if sample is None:
                continue
            start,actions,choices,scenes = sample
            endpoints = [scenes[v].positions[-1] for v in ('original','relevant')]
            free = simulate(start,actions,())[-1]
            if endpoints[k]!=free:
                continue
            # Prevent elimination just by noticing a candidate cell contains a wall.
            if any(set(choices).intersection(s.walls) for s in scenes.values()):
                continue
            hashes = {map_hash(s.walls) for s in scenes.values()}
            if len(hashes)==3 and not hashes.intersection(forbidden):
                break
        forbidden.update(hashes)
        choices = _choices(choices,endpoints,pair,rng)
        family = f'fresh-{i:03d}'
        base = scenes['original']
        assert len(set(choices))==4 and endpoints[0]!=endpoints[1]
        for v in VARIANTS:
            scene = scenes[v]
            assert simulate(start,actions,scene.walls)==scene.positions
            assert (scene.positions[-1]!=base.positions[-1])==(v=='relevant')
            if v in ('relevant','irrelevant'):
                assert len(set(base.walls)^set(scene.walls))==2
            if v in ('irrelevant','appearance'):
                assert scene.positions==base.positions
            name = f'images/{family}-{v}.png'
            (DEST/'images').mkdir(exist_ok=True,parents=True)
            render_grid(scene.walls,start,style=scene.style,cell_size=56,axis_labels=True).save(DEST/name)
            rows.append(dict(family_id=family,variant=v,horizon=4,image=name,actions=actions,
                choices=choices,start=start,walls=scene.walls,positions=scene.positions,
                answer_index=choices.index(scene.positions[-1]),no_wall_index=choices.index(free)))
    raw = ''.join(json.dumps(r)+'\n' for r in rows).encode()
    assert len(rows)==480
    correct = {v:sum(r['answer_index']==r['no_wall_index'] for r in rows if r['variant']==v)
               for v in VARIANTS}
    assert set(correct.values())=={60}
    (DEST/'pairs.jsonl').write_bytes(raw)
    print(json.dumps(dict(seed=SEED,manifest=hashlib.sha256(raw).hexdigest(),families=120,
        attempts=attempts,unique_layouts=360,no_wall_correct=correct,no_wall_both=0),indent=2))


if __name__=='__main__':
    generate()
