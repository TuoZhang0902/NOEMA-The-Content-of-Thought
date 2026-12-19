"""Recompute debug counts and the exploratory wall-blind suffix comparison."""

from pathlib import Path
from collections import Counter
import json

base = Path(__file__).resolve().parent
rows = list(map(json.loads, (base / "groups.jsonl").read_text().splitlines()))
assert len(rows) == len({r["group"] for r in rows}) == 80
scores = json.loads((base / "debug-score.json").read_text())["by_seed"]["4776"]


def pair(r, m):
    return all(r["pred"][m][v] == r["gold"][v] for v in ("B", "O1"))


for m, s in scores.items():
    hits = sum(pair(r, m) for r in rows)
    assert [hits, 80] == s["pairs"]["all"]["pair"]
    print(m, hits)


def replay(cell, actions, walls):
    pos = list(map(int, cell))
    seq = [cell]
    for a in actions:
        delta = dict(up=(-1, 0), down=(1, 0), left=(0, -1), right=(0, 1))[a]
        dest = [max(1, min(6, v + d)) for v, d in zip(pos, delta)]
        if dest not in walls:
            pos = dest
        seq.append("%d%d" % tuple(pos))
    return seq


for name in ("all", "primary"):
    subset = [x for x in rows if x["k"] < 4 and (name == "all" or x["matched"])]
    assert len(subset) == (60 if name == "all" else 54)
    c = Counter()
    for r in subset:
        k = r["k"]
        t = r["targets"]
        actions = r["actions"][k:]
        assert (
            t["control"][-1] != t["shift"][-1] != t["local"][-1]
            and t["control"][-1] != t["local"][-1]
        )
        for a, seq in t.items():
            assert replay(seq[0], actions, r["walls"]) == seq
        # Compare whole paths to catch collisions even if endpoints reconverge.
        for arm in ("control", "shift"):
            assert replay(t[arm][0], actions, []) == t[arm]
        random_path = replay(t["random"][0], actions, [])
        collision = random_path != t["random"]
        c["random_wall_n"] += collision
        for m in ["D", "R", "clip"]:
            p = (
                {a: replay(seq[0], actions, [])[-1] for a, seq in t.items()}
                if m == "clip"
                else {a: v["final"] for a, v in r["edit"][m].items()}
            )
            ok = p["control"] == t["control"][-1]
            j = ok and p["shift"] == t["shift"][-1]
            c[m + "J"] += j
            c[m + "J2"] += ok and p["shift"] == t["local"][-1]
            c[m + "random"] += p["random"] == t["random"][-1]
            if collision:
                c[m + "_random_wall_hits"] += p["random"] == t["random"][-1]
            if m != "clip":
                c[m + "pair"] += pair(r, m)
                c[m + "J_without_pair"] += j and not pair(r, m)
            if m == "D":
                c["wall_branch"] += (
                    r["edit"]["D"]["wall_only"]["states"][k - 1] == t["shift"][0]
                )
                c["wall_end"] += p["wall_only"] == t["shift"][-1]
                c["pos_only_follow"] += p["pos_only"] == t["shift"][-1]
    for m in "DR":
        report = scores[m]["interventions"][name]
        for a in ["J", "J2"]:
            assert report[a] == [c[m + a], len(subset)]
        assert report["random_end"] == [c[m + "random"], len(subset)]
    for a in ("wall_branch", "pos_only_follow"):
        assert scores["D"]["interventions"][name][a] == [c[a], len(subset)]
    if name == "all":
        assert c["random_wall_n"] == 5
        assert [c[m + "_random_wall_hits"] for m in ("D", "R", "clip")] == [5, 0, 0]
    print(name, dict(c))
