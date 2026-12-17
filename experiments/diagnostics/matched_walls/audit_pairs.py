"""Independently audit the frozen first-wall run. Run from the experiment root.

python audit_pairs.py --data outputs/data --outputs results > outputs/audit.json
All point estimates are recomputed. The bounds are checked for validity only,
without rerunning NumPy's 10,000 bootstrap draws.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


MANIFEST = "1120f1a40bc9f878898fb2b3f47afac29f15b6951623b1a820f4d3f06e5b9655"
CHECKPOINTS = {
    "C1": ("dd32b645d626c7c7d2020094657a8a7e9476daeb55428f74d6fbeabbab563616", 0.1),
    "C2": ("ed81cc2ad41bac46f34123eeafe43a669e82ee172a82cb236c11d17370efd757", 0.5),
}


def check(ok, label):
    if not ok:
        raise ValueError(str(label))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["family_id"], r["variant"])
        check(key not in rows, ("duplicate", key))
        rows[key] = r
    check(len(rows) == 1600, path)
    return rows


def count_pairs(tasks, predictions):
    totals = defaultdict(Counter)
    for (family, view), task in tasks.items():
        if view != "control":
            continue
        step = task["collision_step"]
        c, b = (predictions[family, v] for v in ("control", "blocked"))
        t = step - 1
        check(c["gold"][t] != b["gold"][t] and c["gold"][-1] != b["gold"][-1], family)
        hits = {}
        for r in (c, b):
            v = r["variant"]
            hits["final_" + v] = r["answer"] == r["gold"][-1]
            for j, (p, g) in enumerate(zip(r["positions"], r["gold"], strict=True), 1):
                hits[f"move_{j}_{v}"] = p == g
            hits["position_" + v] = hits[f"move_{step}_{v}"]
        hits["families"] = 1
        hits["both_final_correct"] = hits["final_control"] and hits["final_blocked"]
        hits["blocked_answer_at_no_wall_endpoint"] = b["answer"] == c["gold"][-1]
        hits["same_answer"] = c["answer"] == b["answer"]
        hits["identical_positions_at_t"] = c["positions"][t] == b["positions"][t]
        hits["both_positions_correct_at_t"] = hits["position_control"] and hits["position_blocked"]
        totals["all"].update(hits)
        totals[f"step_{step}"].update(hits)
        if step <= 3:
            totals["steps_1_to_3"].update(hits)
    return totals


def audit_run(folder, name, tasks, images, reported):
    run = json.loads((folder / "run.json").read_text())
    path = folder / "predictions.jsonl"
    checkpoint, weight = CHECKPOINTS[name]
    expected = dict(status="complete", n=1600, epoch=5, condition="C_position", aux_weight=weight,
                    checkpoint_sha256=checkpoint, predictions_sha256=digest(path),
                    manifest_sha256=MANIFEST, images_sha256=images)
    for field, value in expected.items():
        check(run[field] == value, (name, field))
    check(run["spec"]["aux_weight"] == weight and run["spec"]["answer_format"] == "digits", name)
    for field, value in reported["source"].items():
        native = run["spec"]["base"]["model"] if field == "model" else run.get(field, run["spec"].get(field))
        check(value == native, (name, field, "source"))
    preds = records(path)
    check(tasks.keys() == preds.keys(), (name, "view identifiers"))
    for key, record in preds.items():
        ref = tasks[key]
        for field in ("actions", "events", "start", "collision_step"):
            check(record[field] == ref[field], (name, key, field))
        check(record["gold"] == ref["positions"] and ref["endpoint"] == record["gold"][-1], key)
        for cell in [record["answer"], *record["positions"]]:
            check(len(cell) == 2 and all(type(x) is int and 1 <= x <= 6 for x in cell), key)
    totals = count_pairs(tasks, preds)
    check(run["final_correct"] == totals["all"]["final_control"] + totals["all"]["final_blocked"], name)
    extra = {}
    check(totals.keys() == reported["counts"].keys(), "Missing group")
    for group, counts in totals.items():
        n = counts["families"]
        check(n == {"all": 800, "steps_1_to_3": 600}.get(group, 200), group)
        extra[group] = {"families": n}
        for metric in ("identical_positions_at_t", "both_positions_correct_at_t"):
            k = counts.pop(metric)
            extra[group][metric] = {"count": k, "fraction": round(k / n, 6)}
        check(dict(counts) == reported["counts"][group], (name, group, "counts"))
    return run, totals, extra


def check_contrasts(first, second, comparison):
    check(comparison["draws"] == 10000 and comparison["seed"] == 47761216, "Bootstrap specification")
    check(comparison["results"].keys() == first.keys(), "Missing contrasts")
    for group, base in first.items():
        estimates = {k: second[group][k] - base[k] for k in base
                     if k != "families" and not k.startswith("move_")}
        for key in ("position", "final"):
            estimates[key + "_did"] = estimates[key + "_blocked"] - estimates[key + "_control"]
        entries = comparison["results"][group]
        check(entries.keys() == estimates.keys(), (group, "contrast fields"))
        for key, count in estimates.items():
            point = count * 100 / base["families"]
            check(math.isclose(entries[key]["pp"], point, abs_tol=0.000051), (group, key))
            low, high = entries[key]["ci95_pp"]
            limit = 200 if key.endswith("_did") else 100
            check(-limit <= low <= high <= limit, (group, key, "interval"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("outputs/data"))
    parser.add_argument("--outputs", type=Path, default=Path("results"))
    args = parser.parse_args()
    summary = json.loads((args.outputs / "summary.json").read_text())
    path = args.data / "pairs.jsonl"
    check(digest(path) == summary["manifest_sha256"] == MANIFEST and summary["families"] == 800, path)
    tasks = records(path)
    images = hashlib.sha256()
    for task in tasks.values():
        raw = (args.data / task["image"]).read_bytes()
        check(raw.startswith(b"\x89PNG\r\n\x1a\n"), task["image"])
        images.update(hashlib.sha256(raw).digest())
    runs, counts, diagnostics = {}, {}, {}
    for name in CHECKPOINTS:
        runs[name], counts[name], diagnostics[name] = audit_run(
            args.outputs / name, name, tasks, images.hexdigest(), summary["models"][name])
    check_contrasts(counts["C1"], counts["C2"], summary["comparison"])
    left, right = runs["C1"]["spec"], runs["C2"]["spec"]
    differences = {key: [left.get(key), right.get(key)] for key in sorted(left.keys() | right.keys())
                   if key not in left or key not in right or left[key] != right[key]}
    result = dict(verified_views=1600, verified_predictions=3200, images_sha256=images.hexdigest(),
                  counts_and_point_contrasts_verified=True, interval_check="Shape and bounds only",
                  spec_differences=differences, only_weight_differs=set(differences) == {"aux_weight"},
                  paired_position_diagnostics=diagnostics)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
