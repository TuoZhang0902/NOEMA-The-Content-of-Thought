"""Verify the published aggregates directly from the paired predictions on CPU."""
import json
import sys
from pathlib import Path

from relationship import analyze, load

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "diagnostics"))
from diagnose_positions import summarize


def read(folder, name="summary.json"):
    return json.loads((ROOT / "results" / folder / name).read_text())


def positions(folder):
    rows = load(ROOT / "results" / folder / "predictions.jsonl")
    report = read(folder)
    assert len(rows) == 200 and summarize(list(rows.values())) == report.get("metrics", report)
    return rows


def verify_swaps(size, original):
    folder = "C7-" + size
    report = read(folder)
    rows = [json.loads(line) for line in (ROOT / "results" / folder / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == report["samples"] == 200
    assert {r["family_id"] for r in rows} == {r["donor"] for r in rows} == {k[0] for k in original}
    for r in rows:
        source = original[r["family_id"], "original"]
        assert r["family_id"] != r["donor"]
        assert r["gold"] == source["gold"][-1] and r["baseline"] == source["answer"]
    base = [r["baseline"] == r["gold"] for r in rows]
    assert sum(base)/len(rows) == report["baseline_accuracy"]
    for name in ("slot_shuffle", "control_shuffle"):
        correct = [r[name] == r["gold"] for r in rows]
        accuracy = sum(correct)/len(rows)
        assert report[name] == dict(
            accuracy=accuracy,
            accuracy_drop_pp=round((report["baseline_accuracy"] - accuracy)*100, 3),
            answers_changed=sum(r[name] != r["baseline"] for r in rows),
            correct_to_wrong=sum(b and not c for b, c in zip(base, correct)),
            wrong_to_correct=sum(c and not b for b, c in zip(base, correct)),
        )
    return {r["family_id"]: r["donor"] for r in rows}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    positions("coordinate-C-train200")
    early = positions("coordinate-C-positions")
    c = positions("coordinate-C-epoch5")
    c2 = positions("C2-epoch5-positions")
    c6 = positions("C6-epoch5-positions")
    assert early.keys() == c.keys() == c2.keys() == c6.keys()
    assert all(early[k]["gold"] == c[k]["gold"] == c6[k]["gold"] for k in c)
    assert read("C4-analysis") == dict(samples=200, steps_1_to_3=analyze(c, c2, 3),
                                      steps_1_to_4=analyze(c, c2, 4))
    assert verify_swaps("3B", c2) == verify_swaps("7B", c6)
    for run, folder in [("C2-aux05", "C2-epoch5-positions"), ("C6-7B-aux05", "C6-epoch5-positions")]:
        p = read(run, "progress.json")
        assert p["status"] == "complete" and p["step"] == 2500
        assert p["epochs"][-1]["val_accuracy"] == read(folder)["metrics"]["final_answer"]["accuracy"]
    print("Position, paired comparison, intervention and training summaries verified.")
