"""Single-example training and atomic optimizer-boundary checkpoints."""

import json
import os
import random
import time
from collections import Counter
from hashlib import sha256
from pathlib import Path
from importlib.metadata import version
import torch
from outputs.exp3.src.train import learning_rate_at, own_output
from .network import System
from .preflight import P, TRAIN, digest, read, rows
from .trajectory import parse

PLAN = P / "phase2-v02"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(plan, stem):
    path = plan / (stem + ".jsonl")
    require(digest(path) == read(plan / "summary.json")["sha256"][path.name], stem)
    return list(rows(path))


def examples(split, plan=PLAN):
    require(split in ("train", "val"), "invalid split")
    a, b = (manifest(plan, split + "_" + kind) for kind in ("inputs", "targets"))
    require(len(a) == len(b) == {"train": 2000, "val": 200}[split], "training coverage")
    seen = set()
    for x, y in zip(a, b):
        require(x["id"] == y["id"] and x["id"] not in seen, "target mismatch")
        seen.add(x["id"])
        require(digest(TRAIN / x["image"]) == x["image_sha256"], "changed image")
    return [(TRAIN / x["image"], x["actions"], y["text"]) for x, y in zip(a, b)]


def signature(mode, seed, tiny):
    home = Path(__file__).parent
    return dict(
        model=mode,
        seed=seed,
        tiny=tiny,
        torch=str(torch.__version__),
        plan=digest(PLAN / "summary.json"),
        packages={
            k: version(k)
            for k in (
                "transformers",
                "peft",
                "safetensors",
                "tokenizers",
                "numpy",
                "Pillow",
            )
        },
        exp3={
            f.name: digest(f)
            for f in sorted(Path("outputs/exp3/src").glob("*.py"))
            if f.name
            in ("__init__.py", "train.py", "dataset.py", "model.py", "coords.py")
        },
        code={p.name: digest(p) for p in sorted(home.glob("*.py"))},
    )


def parameters(net):
    return {k: p for k, p in net.named_parameters() if p.requires_grad}


def atomic(path, obj):
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save(path, net, opt, spec, logs):
    state = dict(
        spec=spec,
        logs=logs,
        weights={k: p.detach().cpu() for k, p in parameters(net).items()},
        optimizer=opt.state_dict(),
        rng=torch.get_rng_state(),
        py=random.getstate(),
    )
    if net.device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state()
    atomic(path, state)


def restore(path, net, spec, opt=None):
    data = torch.load(path, map_location="cpu", weights_only=True)
    spec = {
        **spec,
        **(
            {"trainable": sum(x.numel() for x in parameters(net).values())}
            if "trainable" in data["spec"]
            else {}
        ),
    }
    require(data["spec"] == spec, "checkpoint identity mismatch")
    params = parameters(net)
    require(data["weights"].keys() == params.keys(), "parameters mismatch")
    for k, p in params.items():
        w = data["weights"][k]
        require(w.shape == p.shape and torch.isfinite(w).all(), k)
        p.detach().copy_(w)
    if opt is not None:
        opt.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["rng"])
        random.setstate(data["py"])
        if net.device.type == "cuda":
            torch.cuda.set_rng_state(data["cuda"])
    return data["logs"]


def update(net, opt, batch, step):
    net.train()
    opt.zero_grad(set_to_none=True)
    lr = learning_rate_at(step, 2500, 1e-4, 250, 1e-5)
    for group in opt.param_groups:
        group["lr"] = lr
    values = []
    fields = []
    for x in batch:
        loss = net.objective(*x)
        require(torch.isfinite(loss), "nonfinite objective")
        (loss / len(batch)).backward()
        values.append(loss.detach().item())
        if net.mode == "D":
            fields.append(net.fields)
    pars = parameters(net)
    require(all(p.grad is not None for p in pars.values()), "disconnected branch")
    norm = torch.nn.utils.clip_grad_norm_(
        list(pars.values()), 1.0, error_if_nonfinite=True
    )
    require(norm > 0, "zero gradient")
    opt.step()
    return dict(
        step=step,
        lr=lr,
        fields=fields,
        loss=sum(values) / len(values),
        grad_norm=float(norm),
    )


@torch.no_grad()
def validate(net, batch):
    from .trajectory import encode, decode

    net.eval()
    hits = 0
    records = []
    counts = [Counter() for _ in range(4)]
    for path, moves, text in batch:
        gold = parse(text, True)
        pred = net.predict(path, moves)
        hits += int(pred["final"] == gold["final"])
        for c, s in zip(counts, pred["states"]):
            c[s] += 1
        if net.mode == "D":
            net.objective(path, moves, text)
            pred["teacher_fields"] = net.fields
        if net.mode == "R":
            teach, _ = net.recurrent(
                path, moves, teacher=list(map(encode, gold["states"]))
            )
            pred["teacher"] = list(map(decode, teach))
        records.append(dict(image=str(path), prediction=pred, truth=gold["states"]))
    collapse = any(c and max(c.values()) >= 0.95 * len(batch) for c in counts)
    if net.mode == "D" and records and not any(counts):
        collapse = True  # No parseable trajectory to populate any step histogram.
    report = dict(hits=hits, n=len(batch), collapse=collapse, records=records)
    if net.mode == "R":
        report["step_diagnostics"] = []
        for i in range(4):
            teacher = free = 0
            prev = {"right": [0, 0], "wrong": [0, 0]}
            for row in records:
                truth, pred = row["truth"], row["prediction"]
                teacher += int(pred["teacher"][i] == truth[i])
                hit = int(pred["states"][i] == truth[i])
                free += hit
                if i:
                    counts = prev[
                        "right" if pred["states"][i - 1] == truth[i - 1] else "wrong"
                    ]
                    counts[0] += hit
                    counts[1] += 1
            report["step_diagnostics"].append(
                dict(
                    teacher=teacher,
                    free=free,
                    gap=(teacher - free) / len(batch),
                    previous=prev if i else None,
                )
            )
    return report


def train(mode, seed, out, *, tiny=False, device="cpu", stop=2500, resume=False):
    require(1 <= stop <= 2500 and seed in (4776, 4777, 4778), "bad step/seed")
    spec = signature(mode, seed, tiny)
    spec["device"] = device
    out.mkdir(parents=True, exist_ok=resume)
    with own_output(out):
        return _loop(mode, seed, out, tiny, device, stop, resume, spec)


def _loop(mode, seed, out, tiny, device, stop, resume, spec):
    path = out / "last.pt"
    data, val = examples("train"), examples("val")
    random.seed(seed)
    net = System(mode, tiny, seed).to(device)
    spec["trainable"] = sum(x.numel() for x in parameters(net).values())
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if not tiny:
        net.core.backbone.model.language_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    opt = torch.optim.AdamW(list(parameters(net).values()), lr=1e-4, weight_decay=0.01)
    logs = restore(path, net, spec, opt) if resume else []
    require(
        all(x["step"] == i for i, x in enumerate(logs, 1)), "missing training steps"
    )
    require(len(logs) <= stop, "refuse rewind")
    if logs and logs[-1].get("collapse"):
        raise RuntimeError("validation collapse requires review")
    for i in range(len(logs), stop):
        epoch, offset = divmod(i, 500)
        order = torch.randperm(
            2000, generator=torch.Generator().manual_seed(seed + epoch)
        ).tolist()
        ids = order[offset * 4 : offset * 4 + 4]
        start = time.monotonic()
        entry = update(net, opt, [data[j] for j in ids], i + 1)
        entry.update(indices=ids, seconds=time.monotonic() - start)
        if (i + 1) % 500 == 0:
            stats = validate(net, val)
            atomic(out / f"validation-{epoch+1}.pt", stats)
            entry.update(collapse=stats["collapse"], validation=stats["hits"])
        if device == "cuda":
            entry["peak_bytes"] = torch.cuda.max_memory_allocated()
        logs.append(entry)
        if (i + 1) % 50 == 0 or i + 1 == stop:
            save(path, net, opt, spec, logs)
        if entry.get("collapse"):
            raise RuntimeError("validation collapse requires review")
    return logs[-1]


def predict_rows(path, identity, inputs, evaluate):
    """Append only complete records. Reject mixed provenance, foreign IDs and bad tails."""
    seen = set()
    with path.open("a+b") as stream:
        import fcntl

        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stream.seek(0)
        for line in stream:
            require(line.endswith(b"\n"), "torn record: preserve and repair separately")
            row = json.loads(line)
            key = row["id"]
            require(
                row["run"] == identity and key in inputs and key not in seen,
                "mixed run",
            )
            seen.add(key)
        for key, x in inputs.items():
            if key not in seen:
                pred = evaluate(x)
                record = dict(id=key, run=identity, pred=pred)
                stream.write((json.dumps(record, allow_nan=False) + "\n").encode())
                stream.flush()
                os.fsync(stream.fileno())


def fingerprint(obj):
    return sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()
