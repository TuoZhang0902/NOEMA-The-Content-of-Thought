"""Schedule and checkpoint tests using a small CPU model and fixed examples."""
import json

import pytest

torch = pytest.importorskip("torch")
from src import train


def test_schedule_endpoints_and_defaults():
    args = train.parse_args(["--data-dir", ".", "--output-dir", "out"])
    assert args.lr_schedule == "constant" and not args.validate_each_epoch
    rates = [train.learning_rate_at(i, 1280, 1e-4, 128, 1e-5) for i in range(1, 1281)]
    assert rates[0] == pytest.approx(1e-4 / 128)
    assert rates[127] == max(rates) == pytest.approx(1e-4)
    assert rates[-1] == pytest.approx(1e-5)
    assert rates[:128] == sorted(rates[:128])
    assert rates[127:] == sorted(rates[127:], reverse=True)


def test_validation_and_resume(tmp_path, monkeypatch):
    class TinyModel(torch.nn.Module):
        middle_block = 1

        def __init__(self):
            super().__init__()
            self.scores = torch.nn.Parameter(torch.zeros(4))

        def forward(self, inputs, answer_index=None, auxiliary=None, aux_weight=0):
            logits = self.scores.expand(inputs["ids"].shape[0], 4)
            if answer_index is None:
                return {"logits": logits}
            loss = torch.nn.functional.cross_entropy(logits, answer_index)
            return dict(logits=logits, loss=loss, answer_loss=loss, aux_loss=loss * 0)

    def pack(processor, root, batch):
        return {"ids": torch.arange(len(batch))}

    monkeypatch.setattr(train, "build_model", lambda spec, device: (TinyModel(), None))
    monkeypatch.setattr(train, "identify_base", lambda *args: {})
    monkeypatch.setattr(train.metadata, "version", lambda name: "fixture")
    monkeypatch.setattr(train, "collate_inputs", pack)
    monkeypatch.setattr("src.dataset.collate_inputs", pack)
    (tmp_path / "grid.png").write_bytes(b"fixture")
    # Opposite labels make validation loss rise while training loss falls.
    for split, answer in [("train", 0), ("val", 1)]:
        rows = [dict(family_id=f"{split}-{i}", image="grid.png", actions=["up"] * 4,
                     choices=[[1, j] for j in range(1, 5)], answer_index=answer)
                for i in range(4)]
        (tmp_path / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def run(name, *extra):
        args = train.parse_args([
            "--data-dir", str(tmp_path), "--output-dir", str(tmp_path / name),
            "--device", "cpu", "--epochs", "3", "--limit", "2", "--grad-accum", "1",
            "--lr-schedule", "cosine", "--warmup-ratio", "0.33", "--min-lr", "1e-5",
            "--validate-each-epoch", *extra,
        ])
        train.train(args)
        return torch.load(tmp_path / name / "last.pt", weights_only=True)

    full = run("full")
    run("paused", "--max-steps", "3")
    resumed = run("paused", "--resume")
    assert resumed["spec"]["val_examples"] == 4
    assert [r["lr"] for r in full["history"]] == [r["lr"] for r in resumed["history"]]
    assert torch.equal(full["weights"]["scores"], resumed["weights"]["scores"])
    best = torch.load(tmp_path / "paused/best.pt", weights_only=True)
    assert best["epoch"] == 1
    assert best["val_loss"] < resumed["epoch_history"][-1]["val_loss"]
    assert not torch.equal(best["weights"]["scores"], resumed["weights"]["scores"])
    with pytest.raises(ValueError, match="Resume requires"):
        run("paused", "--resume", "--epochs", "4")
