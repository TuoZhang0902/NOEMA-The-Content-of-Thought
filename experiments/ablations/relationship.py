"""C4 paired validation transitions for the original and stronger position losses."""
import json
import math
from collections import Counter
from pathlib import Path


def load(path):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["family_id"], r["variant"])
        if key in rows or len(r["gold"]) != 4 or len(r["positions"]) != 4:
            raise ValueError(f"Invalid example: {key}")
        rows[key] = r
    return rows


def analyze(a, b, n):
    if a.keys() != b.keys() or not a:
        raise ValueError("Expected paired maps")
    groups = {name: Counter() for name in ("improved", "unchanged", "worsened")}
    labels = ("both_wrong", "wrong_to_correct", "correct_to_wrong", "both_correct")
    for key, x in a.items():
        y = b[key]
        if x["gold"] != y["gold"]:
            raise ValueError(f"Trajectory mismatch: {key}")
        gold = x["gold"]
        def score(row):
            return sum(row["positions"][i] == gold[i] for i in range(n))
        delta = score(y) - score(x)
        group = "improved" if delta > 0 else "worsened" if delta < 0 else "unchanged"
        index = 2 * (x["answer"] == gold[-1]) + (y["answer"] == gold[-1])
        groups[group][labels[index]] += 1
    totals = sum(groups.values(), Counter())
    for counts in groups.values():
        size = sum(counts.values())
        for label in labels:
            counts[label] += 0
        counts.update(total=size, net_gain=counts["wrong_to_correct"] - counts["correct_to_wrong"])
        for model, field in (("C", "correct_to_wrong"), ("C2", "wrong_to_correct")):
            counts[model + "_accuracy"] = round((counts["both_correct"] + counts[field])/size, 4) if size else None
    wins, losses = totals["wrong_to_correct"], totals["correct_to_wrong"]
    m = wins + losses
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(min(wins, losses)+1)) / 2**m)
    return dict(groups=groups, final_transitions=totals, mcnemar_exact_p=round(p, 6))


if __name__ == "__main__":
    a, b = [load(Path("outputs") / folder / "predictions.jsonl")
            for folder in ("coordinate-C-epoch5", "C2-epoch5-positions")]
    if len(a) != 200:
        raise ValueError("Expected 200 validation maps")
    report = dict(samples=len(a), steps_1_to_4=analyze(a, b, 4), steps_1_to_3=analyze(a, b, 3))
    out = Path("outputs/C4-analysis")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
