"""Check the 800-pair design and pixel evidence independently of project code."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from PIL import Image


def validate(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('outputs/data'))
    root = parser.parse_args().data
    meta = json.loads((root / 'metadata.json').read_text())
    layouts = set(Path('previous-layouts.txt').read_text().splitlines())
    validate(len(layouts) == 3480, 'history length')
    validate(sha256('\n'.join(sorted(layouts)).encode()).hexdigest() == meta['excluded_sha256'], 'history')
    manifest = (root / 'pairs.jsonl').read_bytes()
    validate(sha256(manifest).hexdigest() == meta['manifest_sha256'], 'manifest')
    lines = [json.loads(row) for row in manifest.splitlines()]
    validate(len(lines) == 1600, 'view count')
    rgb, strata, seen = sha256(), Counter(), set()
    delta = dict(up=(-1,0), down=(1,0), left=(0,-1), right=(0,1))
    for control, edit in zip(lines[::2], lines[1::2], strict=True):
        fid = control['family_id']
        validate(fid not in seen and fid == edit['family_id'], fid)
        seen.add(fid)
        validate((control['variant'], edit['variant']) == ('control', 'blocked'), fid)
        validate(all(control[k] == edit[k] for k in ('collision_step','actions','start')), fid)
        t = control['collision_step']
        strata[t, control['actions'][t-1], len(control['walls'])] += 1
        walls = []
        for row in (control, edit):
            current = set(map(tuple, row['walls']))
            walls.append(current)
            fingerprint = sha256(json.dumps(sorted(current), separators=(',',':')).encode()).hexdigest()
            validate(fingerprint not in layouts and len(current) == len(row['walls']), fid)
            layouts.add(fingerprint)
            r,c = row['start']
            validate((r,c) not in current, fid)
            path, hits = [], []
            for k, action in enumerate(row['actions'], 1):
                dr,dc = delta[action]
                dest = r+dr,c+dc
                validate(all(1 <= z <= 6 for z in dest), fid)
                if dest in current:
                    hits.append(k)
                else:
                    r,c = dest
                path.append([r,c])
            validate(hits == ([] if row is control else [t]), fid)
            validate(path == row['positions'] and path[-1] == row['endpoint'], fid)
            with Image.open(root / row['image']) as im:
                validate(im.mode == 'RGB' and im.size == (364,364), fid)
                rgb.update(im.tobytes())
                for i in range(1,7):
                    for j in range(1,7):
                        pixel = im.getpixel((56*j+11,56*i+4))
                        expected = (51,65,85) if (i,j) in current else (
                            (193,54,22) if [i,j] == row['start'] else (249,250,247))
                        validate(pixel == expected, (fid,i,j,pixel,expected))
        x,y = walls
        validate(len(x-y) == len(y-x) == 1, fid)
        validate(y-x == {tuple(control['positions'][t-1])}, fid)
        validate(control['positions'][:t-1] == edit['positions'][:t-1], fid)
        for k in range(t-1,4):
            validate(sum(abs(a-b) for a,b in zip(control['positions'][k],edit['positions'][k]))==1, fid)
        if t < 4:
            validate(all(tuple(item['endpoint']) not in x|y for item in (control,edit)), fid)
    validate(rgb.hexdigest() == meta['rgb_sha256'], 'pixels')
    validate(strata == Counter({(s,d,w):10 for s in range(1,5) for d in delta for w in range(4,9)}), 'strata')
    print('Verified all 800 pairs and 1,600 RGB images. All 80 design cells contain 10 pairs each.')
    print('No overlap with 3,480 previous wall layouts. Orders and endpoints match all replays.')


if __name__ == '__main__':
    main()
