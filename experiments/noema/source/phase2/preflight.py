"""Run from NOEMA root. Local files only. Output directory must be new."""
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
import tokenizers

P = Path("outputs/phase4")
TRAIN = Path("data/train-v2")
REV = "66285546d2b821cf421d4f5eb2576359d3770cd3"
TOK = Path("outputs/1b/direct/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots") / REV
MOVES = dict(up=(-1, 0), down=(1, 0), left=(0, -1), right=(0, 1))
GRID = list(product(range(1, 7), repeat=2))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return map(json.loads, path.read_text().splitlines())


def walk(x, start, actions):
    pos = tuple(start)
    walls = set(map(tuple, x["walls"]))
    assert pos in GRID and pos not in walls
    for act in actions:
        q = tuple(a+b for a, b in zip(pos, MOVES[act]))
        wall = q in walls
        if not wall and q in GRID:
            pos = q
        yield q, wall, pos


def rc(z):
    return "%d%d" % tuple(z)


def target(x):
    assert len(x["actions"]) == len(x["positions"]) == 4
    lines = []
    for k, (q, wall, pos) in enumerate(walk(x, x["start"], x["actions"]), 1):
        assert list(pos) == x["positions"][k-1]
        lines.extend([f"Step {k}", "Candidate: "+rc(q),
                      "Wall: "+("Yes" if wall else "No"), "Pos: "+rc(pos)])
    return "\n".join(lines+["Final: "+rc(pos)])


def dist(a, b):
    return sum(abs(i-j) for i, j in zip(a, b))


def donor(x):
    k = x["t"]
    q, s = tuple(x["q"]), tuple(x["s"])
    assert dist(q, s) == 1 and x["positions"][k-1] == list(q)
    paths = {z: [p for _, _, p in walk(x, z, x["actions"][k:])]
             for z in GRID if list(z) not in x["walls"]}
    a, b = paths[q][-1], paths[s][-1]
    assert a != b and list(a) == x["positions"][-1]
    def draw(pool, role):
        def rank(z):
            key = f"47761220/{x['sample_id']}/{role}/{rc(z)}"
            return sha256(key.encode()).digest()
        return min(pool, key=rank, default=None)

    others = [z for z in paths if z != q]
    local = [z for z in others if paths[z][-1] not in (a, b)]
    def score(z):
        return (abs(dist(paths[z][-1], a)-dist(b, a)), dist(z, q))
    near = [z for z in local if dist(z, q) <= 2]
    best = min(map(score, near), default=None)
    z = draw([z for z in near if score(z) == best], "local")
    same = [u for u in others if paths[u][-1] == a]
    distinct = [u for u in same if paths[u] != paths[q]]
    probes = dict(control=q, shift=s, local=z, random=draw(others, "random"),
                  merge=draw(distinct or same, "merge"))
    return dict(group=x["group_id"], recipient=x["sample_id"], k=k,
                direction=x["direction"], w=x["w"], dy1=dist(b, a),
                dx=dist(z, q) if z else None, dy2=dist(paths[z][-1], a) if z else None,
                merge_distinct=bool(distinct), exact=bool(z and score(z)[0] == 0),
                arms={r: [rc(u), *map(rc, paths[u])] if u else None for r, u in probes.items()})


def main(out):
    if not __debug__:
        raise RuntimeError("assertions required")
    data = defaultdict(list)
    stats = {}
    frozen = read(P/"frozen-v1/FREEZE.json")
    a, b = P/"candidate-v1/candidate.json", P/"4b-v1/manifest.json"
    assert digest(a) == frozen["candidate_sha256"] == read(b)["parent"]
    assert digest(b) == read(P/"4b-frozen-v1/FREEZE.json")["manifest_sha256"]
    hist = read(a)["historical"]
    assert digest(TRAIN/"metadata.json") == hist[str(TRAIN/"metadata.json")]
    hashes = read(TRAIN/"metadata.json")["image_content_sha256"]
    tok = tokenizers.Tokenizer.from_file(str(TOK/"tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    eos = read(TOK/"tokenizer_config.json")["eos_token"]
    assert tok.token_to_id(eos) == 151645
    stats.update(revision=REV, tokenizer=digest(TOK/"tokenizer.json"),
                 tokenizers=tokenizers.__version__, eos=151645, candidate=digest(a), roster=digest(b))
    ids = set()
    for split, count in [("train", 2000), ("val", 200)]:
        path = TRAIN/(split+".jsonl")
        assert digest(path) == hist[str(path)]
        lengths = Counter()
        for x in rows(path):
            sid = x["family_id"]
            assert sid not in ids and x["variant"] == "original"
            ids.add(sid)
            assert x["image"] == f"images/{sid}/original/step-0.png"
            assert digest(TRAIN/x["image"]) == hashes[x["image"]]
            assert x["positions"][-1] == x["choices"][x["answer_index"]]
            text = target(x)
            tokens = tok.encode(text+eos, add_special_tokens=False).ids
            assert tokens[-1] == 151645 and tok.decode(tokens[:-1]) == text
            assert len(tokens) <= 128
            lengths[len(tokens)] += 1
            data[split+"_inputs"].append(dict(id=sid, actions=x["actions"], image=x["image"],
                                               image_sha256=hashes[x["image"]]))
            data[split+"_targets"].append(dict(id=sid, text=text, tokens=tokens))
        assert sum(lengths.values()) == count
        stats[split] = dict(lengths=lengths, manifest=digest(path))
    for split, n in [("debug", 1), ("confirm", 5)]:
        folder = P/"candidate-v1"/split
        labels = P/"4b-v1"/split/"labels.jsonl"
        assert digest(labels) == read(b)["splits"][split]["labels"]
        for name in ("inputs", "labels"):
            assert digest(folder/(name+".jsonl")) == frozen["splits"][split][name+"_sha256"]
        groups = {x["group_id"] for x in rows(labels)}
        assert len(groups) == 80*n
        inputs = {}
        for x in rows(folder/"inputs.jsonl"):
            sid = x["sample_id"]
            assert sid not in ids and set(x) == {"sample_id", "image", "image_sha256", "actions"}
            ids.add(sid)
            assert x["image"] == f"images/{sid}.png" and digest(folder/x["image"]) == x["image_sha256"]
            inputs[sid] = x
            data[split+"_inputs"].append(x)
        assert len(inputs) == frozen["splits"][split]["images"]
        views = defaultdict(dict)
        for x in rows(folder/"labels.jsonl"):
            assert inputs.pop(x["sample_id"])["actions"] == x["actions"]
            target(x)
            views[x["group_id"]][x["view"]] = x
        assert not inputs
        strata = Counter()
        for gid, bundle in sorted(views.items()):
            assert set(bundle) == {"B", "O1", "O2"}
            if gid not in groups:
                continue
            x, block = bundle["O1"], bundle["B"]
            k = x["t"]
            assert x["actions"] == block["actions"] and block["positions"][k-1] == x["s"]
            assert x["q"] in block["walls"] and x["q"] not in x["walls"]
            strata[k, x["direction"], x["w"]] += 1
            data[split+"_roster"].append(dict(group=gid, k=k, ids={v:r["sample_id"] for v,r in bundle.items()}))
            if k < 4:
                data[split+"_donors"].append(donor(x))
        assert len(strata) == 80 and set(strata.values()) == {n}
        d = data[split+"_donors"]
        primary = Counter((r["k"], r["direction"], r["w"]) for r in d
                          if r["exact"] and r["dx"] == 1)
        assert len(d) == 60*n and all(r["arms"]["local"] and r["dy1"] == 1 for r in d)
        if split == "confirm":
            assert Counter(primary.values()) == Counter({5:43, 4:15, 3:2})
        stats[split] = dict(primary=sum(primary.values()), strata_sizes=Counter(primary.values()),
                            images=len(views)*3, groups=len(groups), eligible=len(d),
            exact=sum(r["exact"] for r in d), merge=sum(bool(r["arms"]["merge"]) for r in d),
            distinguishable=sum(r["merge_distinct"] for r in d),
            distances=Counter(str((r["dx"], r["dy1"], r["dy2"])) for r in d))
    out.mkdir(parents=True, exist_ok=False)
    for key, records in data.items():
        (out/(key+".jsonl")).write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in records))
    stats["sha256"] = {p.name:digest(p) for p in sorted(out.glob("*.jsonl"))}
    (out/"summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True)+"\n")
    del stats["sha256"]
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
