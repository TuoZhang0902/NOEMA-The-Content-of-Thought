"""Check the saved predictions in this repository or a specified checkout."""

import csv, json, sys
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[1]
if len(sys.argv) > 1 and not sys.argv[1].startswith("--"):
    base = Path(sys.argv[1]) / "experiments"


def read(p):
    return list(map(json.loads, (base / p).read_text().splitlines()))


maps = {x["id"]: x for x in csv.DictReader((base / "noema/paired.csv").open())}
assert len(maps) == 200
for key, folder in [
    ("C1", "coordinate-C-epoch5"),
    ("C2", "C2-epoch5-positions"),
    ("C6", "C6-epoch5-positions"),
]:
    for r in read(f"ablations/results/{folder}/predictions.jsonl"):
        x = maps[r["family_id"]]
        assert x["truth"].split() == ["%d%d" % tuple(i) for i in r["gold"]]
        x[key] = " ".join("%d%d" % tuple(i) for i in r["positions"])
        x[key + "_hit"] = int(r["answer"] == r["gold"][-1])
for k, final in [
    ("C1", "C1_hit"),
    ("C2", "C2_hit"),
    ("C6", "C6_hit"),
    ("D_pos", "D_hit"),
    ("R_free", "R_hit"),
]:
    c = Counter()
    for x in maps.values():
        p = x[k].split()
        g = x["truth"].split()
        w = "wall" in x["true_events"].split()
        assert len(g) == len(p) == 4
        c["pos"] += sum(i == j for i, j in zip(p, g))
        c["full", w] += p == g
        c["final", w] += int(x[final])
    print(
        k,
        "positions, full, endpoints, no-wall (full/final), wall (full/final)",
        c["pos"],
        sum(c["full", w] for w in (False, True)),
        sum(c["final", w] for w in (False, True)),
        *[c[a, w] for w in (False, True) for a in ["full", "final"]],
    )
counts = Counter()
selected = []
for x in maps.values():
    e = x["true_events"].split()
    if "wall" not in e:
        continue
    i = e.index("wall")
    if not i:
        continue
    counts["eligible"] += 1
    g = x["truth"].split()
    f = x["R_free"].split()
    d = x["D_pos"].split()
    if not f[:i] == g[:i] == d[:i]:
        continue
    selected.append(x["id"])
    a, b = map(int, g[i - 1])
    u, v = dict(left=(0, -1), right=(0, 1), up=(-1, 0), down=(1, 0))[
        x["actions"].split()[i]
    ]
    assert g[i] == g[i - 1]
    counts["D stop"] += d[i] == g[i]
    counts["R stop"] += f[i] == g[i]
    counts["R entered wall"] += f[i] == f"{a+u}{b+v}"
    counts["both stop"] += f[i] == g[i] == d[i]
print("First wall after step 1", len(selected), counts)
assert (
    len(selected) == 58
    and counts["eligible"] == 70
    and counts["D stop"] == 57
    and counts["R stop"] == 5
    and counts["R entered wall"] == 53
)
rows = [r for r in read("noema/debug/groups.jsonl") if r.get("matched")]
for m in "DR":
    table = Counter(
        (
            all(x["pred"][m][v] == x["gold"][v] for v in ("B", "O1")),
            all(
                x["edit"][m][v]["final"] == x["targets"][v][-1]
                for v in ("control", "shift")
            ),
        )
        for x in rows
    )
    print(m, "(pair,J)", table)
assert table == {(True, True): 4, (False, True): 46, (False, False): 4}
if "--figure" not in sys.argv:
    sys.exit()
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
r = maps["val-4step-00065"]
raw = next(
    x for x in read("noema/validation.jsonl") if x["epoch"] == 5 and x["id"] == r["id"]
)
assert r["id"] in selected and raw["moves"] == ["down", "up", "left", "left"]
fig = plt.figure(figsize=(6.1, 2.38))
ink = "#192d3a"
teal = "#006c64"
rust = "#a23e1b"


def label(x, y, t, col=ink, sz=8, bold=False, ha="left"):
    fig.text(
        x,
        y,
        t,
        ha=ha,
        va="center",
        fontsize=sz,
        color=col,
        weight="bold" if bold else "normal",
    )


ax = fig.add_axes([0.018, 0.144, 0.286, 0.734])
ax.set(xlim=(0.5, 6.5), ylim=(6.5, 0.5))
ax.set_aspect("equal")
for i in range(1, 7):
    for j in range(1, 7):
        wall = [i, j] in raw["walls"]
        ax.add_patch(
            Rectangle(
                (j - 0.5, i - 0.5),
                1,
                1,
                fc=("#253b49" if wall else "white"),
                ec="#b7c3c9",
                lw=0.55,
            )
        )
ax.add_patch(Circle((4, 5), 0.32, ec=teal, lw=2, fill=False))
ax.text(3, 5, "×", color="white", ha="center", va="center", weight="bold", fontsize=12)
ax.set_xticks(range(1, 7))
ax.set_yticks(range(1, 7))
ax.xaxis.tick_top()
ax.tick_params(length=0, pad=2, labelsize=7)
for s in ax.spines.values():
    s.set_visible(False)
label(0.16, 0.067, "○ Start    × Blocking wall", sz=7.4, ha="center")
label(0.342, 0.918, "Both models reach (5,4). Then they turn left.", sz=9.1, bold=True)
xs = [0.557, 0.669, 0.785, 0.912]
for n, x in enumerate(xs):
    label(
        x,
        0.758,
        ["1  Down", "2  Up", "3  Left", "4  Left"][n],
        sz=7.3,
        bold=True,
        ha="center",
    )
for y, key, title in [
    (0.63, "truth", "Simulator"),
    (0.501, "D_pos", "D  Text"),
    (0.372, "R_free", "R  Recurrent"),
]:
    label(0.342, y, title, sz=7.6, bold=True)
    for i, (x, v) in enumerate(zip(xs, r[key].split())):
        label(
            x,
            y,
            "(%s,%s)" % tuple(v),
            rust if key == "R_free" and i >= 2 else ink,
            8,
            i >= 2,
            "center",
        )
fig.add_artist(
    plt.Line2D(
        [0.342, 0.97], [0.29, 0.29], transform=fig.transFigure, color="#b7c3c9", lw=0.7
    )
)
label(
    0.342,
    0.203,
    "Correct stops at the first wall after a shared correct prefix",
    sz=7.5,
)
label(0.342, 0.084, "D    57 / 58", teal, 9, True)
label(0.585, 0.084, "R    5 / 58", rust, 9, True)
for ext in ["png", "pdf"]:
    fig.savefig(Path(__file__).with_name("First-wall." + ext), dpi=200)
