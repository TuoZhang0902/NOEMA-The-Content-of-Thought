"""Recompute the paper's validation counts using only Python 3.10+."""

import csv, json
from collections import Counter
from pathlib import Path
from source.phase2.trajectory import parse

root = Path(__file__).resolve().parent
delta = dict(up=(-1, 0), down=(1, 0), left=(0, -1), right=(0, 1))


def rc(x):
    return "%d%d" % tuple(x)


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = list(map(json.loads, (root / "validation.jsonl").read_text().splitlines()))
    assert len(data) == 1000
    ids = set()
    paired = []
    result = []
    for epoch, expected in enumerate(
        json.loads((root / "summary.json").read_text())["epochs"], 1
    ):
        c = Counter()
        for x in data:
            if x["epoch"] != epoch:
                continue
            key = (epoch, x["id"])
            assert key not in ids
            ids.add(key)
            prev = x["start"]
            f = x["free"]
            t = x["teacher"]
            g = x["truth"]
            d = parse(x["text"], x["eos"])
            assert d["strict"] and len(f) == len(t) == len(g) == len(x["moves"]) == 4
            events = []
            base = []
            fields = []
            for k, move in enumerate(x["moves"]):
                q = [i + j for i, j in zip(prev, delta[move])]
                wall = q in x["walls"]
                event = (
                    "wall"
                    if wall
                    else ("boundary" if min(q) < 1 or max(q) > 6 else "open")
                )
                events.append(event)
                predicted = rc(prev if event == "boundary" else q)
                assert g[k] == rc(prev if event != "open" else q)
                fields.append([rc(q), "Yes" if wall else "No", g[k]])
                if not k or f[k - 1] == g[k - 1]:
                    assert f[k] == t[k]
                if k:
                    base.append(predicted)
                    c["ignore_match_hits"] += t[k] == predicted
                    c["teacher_" + event + "_hits"] += t[k] == g[k]
                    c["teacher_" + event + "_n"] += 1
                    c["teacher_false_stop"] += event == "open" and t[k] == rc(prev)
                    c["teacher_walk_into_wall"] += wall and t[k] == predicted
                    if wall and f[k - 1] == g[k - 1]:
                        c["prev_correct_wall_entry_n"] += 1
                        c["prev_correct_wall_entry_hits"] += f[k] == predicted
                c[f"f{k+1}_hits"] += f[k] == g[k]
                c[f"t{k+1}_hits"] += t[k] == g[k]
                prev = list(map(int, g[k]))
            a = int(d["final"] == g[-1])
            b = int(f[-1] == g[-1])
            c["D_final"] += a
            c["R_final"] += b
            c["R_full"] += f == g
            c["D_full"] += a and fields == d["fields"]
            c[f"D{a}_R{b}"] += 1
            group = "wall_path" if "wall" in events else "no_wall_path"
            c[group + "_hits"] += b
            c[group + "_n"] += 1
            c["D_" + group] += a
            if epoch == 5:
                paired.append(
                    [
                        x["id"],
                        *map(
                            " ".join, [x["moves"], events, g, d["states"], f, t, base]
                        ),
                        str(a),
                        str(b),
                    ]
                )
        assert c["wall_path_n"] == 103 and c["no_wall_path_n"] == 97
        for k, v in c.items():
            if k not in ("D_wall_path", "D_no_wall_path"):
                assert v == expected.get(k, 0), (epoch, k, v)
        print(
            epoch,
            *(
                c[k]
                for k in (
                    "D_final",
                    "R_final",
                    "R_full",
                    "teacher_wall_hits",
                    "ignore_match_hits",
                )
            ),
        )
        result.append(c)
    with (root / "paired.csv").open() as fp:
        assert list(csv.reader(fp))[1:] == paired
    assert len(ids) == 1000 and len({i for _, i in ids}) == 200
    assert [c["D_wall_path"], c["D_no_wall_path"]] == [101, 97]
    return result


if __name__ == "__main__":
    verify()
