"""Offline contract tests for the shared, image-conditioned training path."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

TRAINING_INSTALLED = all(
    find_spec(package) is not None
    for package in ("torch", "transformers", "peft", "tokenizers")
)


@unittest.skipUnless(
    TRAINING_INSTALLED, "Install the training dependencies to exercise Qwen2.5-VL"
)
class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tiny_training_fixture import create_fixture

        from src.data_tool.grid import render_grid
        from src.train import identify_base

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        model_dir = cls.root / "qwen"
        create_fixture(model_dir)
        cls.base = identify_base(str(model_dir), None)
        # (2, 2) -> up, left, down, right; the fourth frame revisits the start.
        positions = [(1, 2), (1, 1), (2, 1), (2, 2)]
        frames = [f"step_{i}.png" for i in range(4)]
        for cell, filename in zip(positions, frames):
            render_grid([(4, 4)], cell, cell_size=14).save(cls.root / filename)
        cls.row = {
            "family_id": "test-001",
            "input": {
                "image": frames[-1],
                "actions": ["up", "left", "down", "right"],
                "choices": [[3, 6], [2, 2], [3, 4], [1, 1]],
            },
            "target": {"positions": positions, "frames": frames, "answer_index": 1},
        }
        cls.device = torch.device("cpu")

    def build(self, condition):
        from src.train import build_model

        spec = {
            "base": self.base,
            "seed": 17,
            "rank": 2,
            "alpha": 4,
            "dtype": "float32",
            "condition": condition,
            "gradient_checkpointing": condition == "C_position",
        }
        model, processor = build_model(spec, self.device)
        return spec, model, processor

    def test_future_moves_choices_and_labels_cannot_reach_prior_slots(self):
        import torch

        from src.dataset import collate_inputs

        _, model, processor = self.build("A_answer")
        model.eval()
        original = self.row["input"]
        rows = [
            original,
            {**original, "actions": original["actions"][:2] + ["up", "up"]},
            {**original, "choices": list(reversed(original["choices"]))},
            {**original, "image": self.row["target"]["frames"][0]},
        ]
        inputs = collate_inputs(processor, self.root, rows)
        self.assertTrue(
            torch.any(inputs["attention_mask"] == 0), "Test must exercise padded rows"
        )
        with torch.no_grad():
            result = model(inputs, return_slot_states=True)
            alone = model(collate_inputs(processor, self.root, [rows[1]]))
        states = result["slot_states"]
        torch.testing.assert_close(states[0, :2], states[1, :2])
        self.assertFalse(torch.equal(states[0, 2:], states[1, 2:]))
        torch.testing.assert_close(states[0], states[2])
        self.assertFalse(torch.equal(states[0], states[3]))
        torch.testing.assert_close(result["logits"][1], alone["logits"][0])

        # No target field, including a target frame path, is read by the collator.
        altered = {
            **self.row,
            "target": {"answer_index": 3, "frames": ["missing.png"] * 4},
        }
        clean = collate_inputs(processor, self.root, [self.row])
        changed = collate_inputs(processor, self.root, [altered])
        self.assertEqual(clean.keys(), changed.keys())
        for key in clean:
            self.assertTrue(torch.equal(clean[key], changed[key]), key)

    def test_condition_gradients_shared_initialization_and_checkpoint(self):
        import torch

        from src.dataset import CONDITIONS, collate_inputs
        from src.targets import load_or_build_targets
        from src.train import (
            load_for_inference,
            position_targets,
            save_state,
            trainable_parameters,
        )

        baseline = None
        for condition in CONDITIONS:
            with self.subTest(condition=condition):
                spec, model, processor = self.build(condition)
                model.train()
                batch = collate_inputs(processor, self.root, [self.row])
                params = trainable_parameters(model)
                shared = {
                    n: p.detach().clone()
                    for n, p in params.items()
                    if not n.startswith("aux_head.")
                }
                if baseline is None:
                    baseline = shared
                else:
                    self.assertEqual(shared.keys(), baseline.keys())
                    for name in shared:
                        self.assertTrue(torch.equal(shared[name], baseline[name]), name)

                target = None
                if condition == "B_visual":
                    target = load_or_build_targets(
                        model.backbone,
                        processor,
                        self.root,
                        [self.row],
                        self.root / "targets.pt",
                        self.base["identity"],
                    )
                    self.assertFalse(target.requires_grad)
                    self.assertFalse(torch.equal(target[0, 0], target[0, 1]))
                    target.requires_grad_()  # B must detach even when a caller enables gradients.
                if condition == "C_position":
                    target = position_targets([self.row], self.device)
                optimizer = torch.optim.AdamW(params.values(), lr=0.01)
                out = model(
                    batch,
                    answer_index=torch.tensor([1]),
                    auxiliary=target,
                    aux_weight=0.3,
                )
                torch.testing.assert_close(
                    out["loss"], out["answer_loss"] + 0.3 * out["aux_loss"]
                )
                self.assertEqual(out["logits"].shape, (1, 4))
                self.assertTrue(out["loss"].isfinite())
                if condition == "A_answer":
                    self.assertEqual(out["aux_loss"].item(), 0)
                else:
                    self.assertGreater(out["aux_loss"].item(), 0)
                    # The auxiliary loss must reach the selected block and all slot
                    # embeddings. A later decoder block cannot influence this readout.
                    layers = model.backbone.model.language_model.layers
                    middle = len(layers) // 2 - 1
                    middle_adapter = (
                        layers[middle].self_attn.v_proj.lora_B["default"].weight
                    )
                    upper_adapter = (
                        layers[middle + 1].self_attn.v_proj.lora_B["default"].weight
                    )
                    slot_grad, middle_grad, upper_grad = torch.autograd.grad(
                        out["aux_loss"],
                        (model.slots, middle_adapter, upper_adapter),
                        retain_graph=True,
                        allow_unused=True,
                    )
                    self.assertTrue(
                        torch.all(torch.linalg.vector_norm(slot_grad, dim=1) > 0)
                    )
                    self.assertGreater(middle_grad.abs().sum().item(), 0)
                    self.assertIsNone(upper_grad)
                out["loss"].backward()
                self.assertTrue(
                    torch.all(torch.linalg.vector_norm(model.slots.grad, dim=1) > 0)
                )
                self.assertTrue(
                    any(
                        p.grad is not None and p.grad.abs().sum() > 0
                        for n, p in params.items()
                        if "lora_B." in n
                    )
                )
                self.assertTrue(
                    all(
                        not p.requires_grad and p.grad is None
                        for p in model.visual.parameters()
                    )
                )
                if model.aux_head is not None:
                    self.assertGreater(model.aux_head.weight.grad.abs().sum().item(), 0)
                if condition == "B_visual":
                    self.assertIsNone(target.grad)
                optimizer.step()

                run = self.root / condition
                run.mkdir()
                save_state(run, model, optimizer, spec, [{"step": 1}], self.device)
                rebuilt, processor = load_for_inference(run, self.device)
                with torch.no_grad():
                    expected = model.eval()(batch)["logits"]
                    actual = rebuilt(collate_inputs(processor, self.root, [self.row]))[
                        "logits"
                    ]
                self.assertTrue(torch.equal(expected, actual))

    def test_cli_resume_reproduces_weights_and_rejects_changed_images(self):
        import contextlib
        import io
        import json
        import sys
        from unittest.mock import patch

        import torch

        from src.train import main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = self.row["input"]
            image = root / original["image"]
            image.write_bytes((self.root / original["image"]).read_bytes())
            rows = [
                {
                    "family_id": "first",
                    "input": original,
                    "target": {"answer_index": 1},
                },
                {
                    "family_id": "second",
                    "input": {**original, "choices": original["choices"][::-1]},
                    "target": {"answer_index": 2},
                },
            ]
            (root / "A_answer.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )

            def run(output, *options):
                args = [
                    "src.train",
                    "--model",
                    self.base["model"],
                    "--data-dir",
                    str(root),
                    "--output-dir",
                    str(output),
                    "--condition",
                    "A_answer",
                    "--device",
                    "cpu",
                    "--grad-accum",
                    "1",
                    *options,
                ]
                with (
                    patch.object(sys, "argv", args),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    main()

            continuous, resumed = root / "continuous", root / "resumed"
            run(continuous)
            run(resumed, "--max-steps", "1")
            run(resumed, "--resume")
            expected = torch.load(
                continuous / "last.pt", map_location="cpu", weights_only=True
            )
            actual = torch.load(
                resumed / "last.pt", map_location="cpu", weights_only=True
            )
            self.assertEqual(expected["step"], 2)
            self.assertEqual(actual["step"], 2)
            self.assertEqual(expected["weights"].keys(), actual["weights"].keys())
            for name in expected["weights"]:
                self.assertTrue(
                    torch.equal(expected["weights"][name], actual["weights"][name]),
                    name,
                )

            metrics = resumed / "metrics.jsonl"
            metrics.write_text("truncated")
            run(resumed, "--resume")
            self.assertEqual(
                [json.loads(line) for line in metrics.read_text().splitlines()],
                actual["history"],
            )

            image.write_bytes(
                (self.root / self.row["target"]["frames"][0]).read_bytes()
            )
            with self.assertRaisesRegex(ValueError, "Resume requires the same data"):
                run(resumed, "--resume")
