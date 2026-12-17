"""Score matched wall controls and resample whole families within collision step.

python controlled_analysis.py --manifest data/pairs.jsonl \
    --predictions C1=weak/predictions.jsonl C2=strong/predictions.jsonl \
    --compare C1 C2 --output summary.json
Omit --compare for purely descriptive counts, including a single model.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np


VIEWS = ("control", "blocked")
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
SEED = 47761216
DRAWS = 10000


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def cell(x):
    require(len(x) == 2 and all(type(c) is int and 1 <= c <= 6 for c in x), x)
    return tuple(x)


def index_rows(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["family_id"], row["variant"]
        require(key not in result and key[1] in VIEWS, f"Duplicate or unknown view {key}")
        result[key] = row
    return result


def check_maps(manifest):
    """Replay every move, including the one blocked move in each edited map."""
    ids = sorted({key[0] for key in manifest})
    require(ids and len(manifest) == 2 * len(ids), "Incomplete map pairs")
    strata = Counter()
    order, steps = [], []
    for family in ids:
        control, blocked = (manifest[family, view] for view in VIEWS)
        for field in ("start", "actions", "collision_step"):
            require(control[field] == blocked[field], (family, field))
        step = control["collision_step"]
        moves = control["actions"]
        require(len(moves) == 4 and step in range(1, 5), family)
        steps.append(step)
        strata[step, moves[step - 1]] += 1
        layouts = []
        for view, row in zip(VIEWS, (control, blocked)):
            order.append((family, view))
            pos = cell(row["start"])
            walls = set(map(cell, row["walls"]))
            require(pos not in walls and len(walls) == len(row["walls"]), family)
            layouts.append(walls)
            trace, events = [], []
            for t, action in enumerate(moves, 1):
                dr, dc = MOVES[action]
                destination = cell([pos[0] + dr, pos[1] + dc])
                hit = destination in walls
                require(hit == (view == "blocked" and step == t), (family, t))
                if not hit:
                    pos = destination
                trace.append(list(pos))
                events.append("wall" if hit else "move")
            require(row["positions"] == trace and row["events"] == events, family)
            require(row["endpoint"] == trace[-1], family)
        a, b = layouts
        require(len(a - b) == len(b - a) == 1, f"Expected one wall relocation in {family}")
        require(control["endpoint"] != blocked["endpoint"], family)
    require(len(strata) == 16 and len(set(strata.values())) == 1, "Unbalanced steps/directions")
    return order, np.array(steps)


def score(path, manifest, order, steps, digest):
    rows = index_rows(path)
    require(rows.keys() == manifest.keys(), f"Incomplete or extra predictions in {path}")
    metadata = {"predictions_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    sidecar = path.with_name("run.json")
    if sidecar.exists():
        run = json.loads(sidecar.read_text())
        require(run["status"] == "complete" and run["n"] == len(rows), sidecar)
        require(run["manifest_sha256"] == digest, "Manifest hash mismatch")
        require(run["predictions_sha256"] == metadata["predictions_sha256"], "Prediction hash mismatch")
        for key in ("checkpoint_sha256", "condition", "epoch", "aux_weight", "images_sha256",
                    "batch_size", "seed", "model"):
            if key in run:
                metadata[key] = run[key]
        if "spec" in run:
            spec = run["spec"]
            metadata.update(model=spec["base"]["model"], seed=spec["seed"])
    answers, heads = [], []
    for key in order:
        row, task = rows[key], manifest[key]
        for field in ("start", "actions", "events", "collision_step"):
            require(row[field] == task[field], (key, field))
        require(row["gold"] == task["positions"], (key, "gold"))
        answers.append(cell(row["answer"]))
        if row.get("positions") is not None:
            require(len(row["positions"]) == 4, key)
            heads.append([cell(x) for x in row["positions"]])
    require(len(heads) in (0, len(order)), "Missing position predictions")
    gold = np.array([manifest[k]["positions"] for k in order]).reshape(-1, 2, 4, 2)
    answers = np.array(answers).reshape(-1, 2, 2)
    correct = (answers == gold[:, :, -1]).all(axis=-1)
    scores = {
        "final_control": correct[:, 0],
        "final_blocked": correct[:, 1],
        "both_final_correct": correct.all(axis=1),
        "blocked_answer_at_no_wall_endpoint": (answers[:, 1] == gold[:, 0, -1]).all(axis=1),
        "same_answer": (answers[:, 0] == answers[:, 1]).all(axis=1),
    }
    if heads:
        matches = (np.array(heads).reshape(gold.shape) == gold).all(axis=-1)
        for view, matrix in zip(VIEWS, matches.transpose(1, 0, 2)):
            scores["position_" + view] = matrix[np.arange(len(steps)), steps - 1]
            for t in range(4):
                scores[f"move_{t+1}_{view}"] = matrix[:, t]
    return scores, metadata


def describe(scores, steps):
    scopes = {"all": steps > 0, "steps_1_to_3": steps <= 3}
    for t in range(1, 5):
        scopes[f"step_{t}"] = steps == t
    return {
        k: {"families": int(mask.sum()), **{name: int(x[mask].sum()) for name, x in scores.items()}}
        for k, mask in scopes.items()
    }


def compare(first, second, steps):
    """Paired change in pp, with a separate bootstrap for each collision time."""
    delta = {}
    for key in first:
        if key in second and not key.startswith("move_"):
            delta[key] = second[key].astype(int) - first[key].astype(int)
    for kind in ("position", "final"):
        if kind + "_blocked" in delta:
            delta[kind + "_did"] = delta[kind + "_blocked"] - delta[kind + "_control"]
    values = np.column_stack(list(delta.values())) * 100.0
    rng = np.random.default_rng(SEED)

    def summary(observed, replicates):
        bounds = np.percentile(replicates, [2.5, 97.5], axis=0)
        return {key: {"pp": round(float(observed[j]), 4),
                      "ci95_pp": bounds[:, j].round(4).tolist()} for j, key in enumerate(delta)}

    result, draws = {}, []
    for t in range(1, 5):
        block = values[steps == t]
        n = len(block)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        draws.append(weights @ block / n)
        result[f"step_{t}"] = summary(block.mean(axis=0), draws[-1])
    result["steps_1_to_3"] = summary(values[steps <= 3].mean(axis=0), np.mean(draws[:3], axis=0))
    result["all"] = summary(values.mean(axis=0), np.mean(draws, axis=0))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", nargs="+", required=True, metavar="LABEL=PATH")
    parser.add_argument("--compare", nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = index_rows(args.manifest)
    order, steps = check_maps(manifest)
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    models, scores = {}, {}
    for item in args.predictions:
        label, sep, path = item.partition("=")
        require(sep and label and label not in models, item)
        scores[label], meta = score(Path(path), manifest, order, steps, digest)
        models[label] = {"source": meta, "counts": describe(scores[label], steps)}
    report = {
        "manifest_sha256": digest,
        "families": len(steps),
        "definitions": "Counts use each group's family denominator. Position compares the head "
                       "at the assigned contact step on both maps. Move scores use absolute time. "
                       "Steps 1 to 3 exclude endpoint supervision at step 4.",
        "models": models,
    }
    if args.compare:
        a, b = args.compare
        require(a != b and a in scores and b in scores, args.compare)
        left, right = models[a]["source"], models[b]["source"]
        require(left.get("images_sha256") == right.get("images_sha256"), "Image hashes differ")
        differences = [k for k in ("condition", "model", "seed", "epoch", "batch_size")
                       if left.get(k) != right.get(k)]
        report["comparison"] = {
            "change": f"{b} minus {a} in percentage points",
            "other_recorded_differences": differences,
            "did": "Change on blocked maps minus change on controls. Primary position_did uses "
                   "steps_1_to_3 when both runs have position heads. Step 4 is separate.",
            "uncertainty": "Paired percentile bootstrap of families stratified by collision step. "
                           "Conditions on the checkpoints, excluding training-seed variation.",
            "seed": SEED, "draws": DRAWS,
            "results": compare(scores[a], scores[b], steps),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Verified {len(steps)} matched families for {', '.join(models)}. Saved {args.output}")


if __name__ == "__main__":
    main()
