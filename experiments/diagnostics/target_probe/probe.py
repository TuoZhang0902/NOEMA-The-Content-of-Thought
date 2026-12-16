"""Map-held-out position decoding on B's cached post-move target directions."""
import hashlib
import io
import json
import tarfile
from pathlib import Path

import torch
from torch.nn.functional import normalize, one_hot

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = Path.home() / "Downloads/NOEMA_ABC_final.tar.gz"
SEED = 4776


def load():
    manifest = (ROOT / "data/train-v2/train.jsonl").read_bytes()
    with tarfile.open(ARCHIVE) as archive:
        prefix = "experiments/B_n2000_e5_cosine/"
        spec = json.load(archive.extractfile(prefix + "run.json"))["spec"]
        raw = archive.extractfile(prefix + "visual-targets.pt").read()
    digest = hashlib.sha256(manifest).hexdigest()
    assert digest == spec["manifest_sha256"] and spec["visual_target"] == "pooled"
    cache = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    x = cache["targets"].double()
    rows = [json.loads(line) for line in manifest.splitlines()]
    assert len(rows) == len({r["family_id"] for r in rows}) == 2000
    assert len({tuple(sorted(map(tuple, r["walls"]))) for r in rows}) == len(rows)
    assert all(r["variant"] == "original" for r in rows)
    assert x.shape == (2000, 4, 2048) and (x.norm(dim=-1) > 0).all()
    cells = torch.tensor([[r["start"], *r["positions"]] for r in rows])
    assert cells.min() == 1 and cells.max() == 6
    ids = (cells[..., 0] - 1) * 6 + cells[..., 1] - 1
    y = ids[:, 1:]
    # Identical rendered positions on each map must reuse exactly the same vector.
    same = (x[:, 1:] == x[:, :-1]).all(-1)
    assert torch.equal(same, y[:, 1:] == y[:, :-1])
    return normalize(x, dim=-1), y, ids[:, :-1], digest, cache["key"]


def main():
    torch.set_num_threads(4)
    x, y, previous, digest, key = load()
    rng = torch.Generator().manual_seed(SEED)
    folds = torch.randperm(len(y), generator=rng) % 5
    pred, shuffled, majority = [torch.full_like(y, -1) for _ in range(3)]
    for i in range(5):
        train, test = folds != i, folds == i
        a, b = x[train].flatten(0, 1), x[test].flatten(0, 1)
        mean = a.mean(0)
        a, b = a - mean, b - mean
        labels = y[train]
        majority[test] = labels.flatten().mode().values
        # Negative control shuffles complete training trajectories across maps.
        perm = torch.randperm(len(labels), generator=rng)
        target = one_hot(torch.cat([labels, labels[perm]], dim=0), 36).double()
        target = torch.cat(target.chunk(2), dim=-1).flatten(0, 1)
        bias = target.mean(0)
        gram = a.T @ a
        penalty = gram.diagonal().mean().item()
        gram.diagonal().add_(penalty)
        weights = torch.linalg.solve(gram, a.T @ (target - bias))
        scores = (b @ weights + bias).reshape(-1, 4, 2, 36)
        pred[test], shuffled[test] = scores.argmax(-1).unbind(-1)

    assert all((p >= 0).all() for p in (pred, shuffled, majority))
    hit = pred == y
    moved = y != previous
    change = moved[:, 1:]
    both = hit[:, 1:] & hit[:, :-1]
    def count(mask):
        return [int(mask.sum()), mask.numel()]

    # Resample maps so four correlated frames always travel together.
    boot = torch.randint(len(y), (5000, len(y)), generator=rng)
    acc = hit.double().mean(1)[boot].mean(1)
    result = dict(
        seed=SEED, torch=str(torch.__version__), manifest_sha256=digest, cache_key=key,
        correct_total=count(hit), map_bootstrap_95=torch.quantile(acc, torch.tensor(
            [0.025, 0.975], dtype=acc.dtype)).tolist(),
        fold_accuracy=[hit[folds == i].double().mean().item() for i in range(5)],
        steps=[count(step) for step in hit.T], moved=count(hit[moved]),
        stayed=count(hit[~moved]), all_four=count(hit.all(1)),
        both_ends_of_move=count(both[change]),
        unique_map_cells=count(torch.cat([
            hit[:, t][(y[:, :t] != y[:, t:t+1]).all(1)] for t in range(4)])),
        shuffled=count(shuffled == y), majority=count(majority == y),
        uniform=1/36,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
