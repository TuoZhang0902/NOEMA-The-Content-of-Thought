"""Read fixed manifests and prepare image-first inputs for the Qwen backbone.

load_training_rows -> render_prompt -> collate_inputs is the training data path.
A/B/C share image, actions and choices. Intermediate positions and frames stay
in target dictionaries and never enter the input prompt. This module does not
generate images, invent labels, or modify the dataset on disk."""

import json
from pathlib import Path

from PIL import Image

from .coords import class_index

SLOT_TOKENS = tuple(f"<|rs_slot_{step}|>" for step in range(1, 5))
LETTERS = "ABCD"
CONDITIONS = ("A_answer", "B_visual", "C_position")
_ACTIONS = {"up", "down", "left", "right"}
_RULES = (
    "On this 6 by 6 grid, the ring marks the agent and brick tiles are walls. "
    "Coordinates are (row, column), starting at (1, 1) at the top left. "
    "Follow the moves in order. A move into a wall or off the grid consumes "
    "the move and leaves the agent in place."
)


VARIANTS = ("original", "relevant", "irrelevant", "appearance")


def load_records(path):
    """Index saved JSONL records by (family_id, variant), rejecting duplicates."""
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            key = (row["family_id"], row["variant"])
            if key in rows:
                raise ValueError(f"Duplicate {key} at {path.name} line {line_number}")
            rows[key] = row
    return rows


def parse_variants(value):
    """Parse the requested view subset; original-only is the core default."""
    if value is None or value == "all":
        return None
    selected = value.split(",") if isinstance(value, str) else list(value)
    selected = [v.strip() for v in selected]
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(v not in VARIANTS for v in selected)
    ):
        raise ValueError("Use original/relevant/irrelevant/appearance, or all")
    return selected


def _image_path(root, name):
    """Resolve a portable relative PNG path and reject parent traversal."""
    if not isinstance(name, str):
        raise ValueError("Expected a relative image path")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".png":
        raise ValueError(f"Invalid relative PNG path: {name!r}")
    return Path(root) / path


def _check_input(inp, horizons):
    """Validate action count/names and four distinct in-grid answer choices."""
    actions = inp["actions"]
    if (
        not isinstance(actions, list)
        or len(actions) not in horizons
        or any(move not in _ACTIONS for move in actions)
    ):
        raise ValueError(f"Invalid move sequence: {actions!r}")
    choices = inp["choices"]
    if len(choices) != 4 or len({class_index(cell) for cell in choices}) != 4:
        raise ValueError(f"Expected four distinct candidate cells: {choices!r}")


# Fixed manifest loading and schema checks
def load_training_rows(data_dir, condition, limit=None, manifest=None, variants=None):
    """Read saved rows in manifest order and normalize the loader schema.

    Defaults to the condition manifest when present, otherwise train.jsonl.
    Variant filtering precedes the optional example limit. All objectives use
    the same input fields; B/C validate their additional target fields.
    This function reads existing files and never generates training examples."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown training condition: {condition}")
    if limit is not None and limit <= 0:
        raise ValueError("The example limit must be positive")
    selected = parse_variants(variants)
    root = Path(data_dir)
    name = manifest or (
        f"{condition}.jsonl"
        if (root / f"{condition}.jsonl").exists()
        else "train.jsonl"
    )
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Manifest must be relative to the dataset")
    manifest = root / name
    rows = []
    seen = set()
    with manifest.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                variant = row.get("variant", "original")
                if variant not in VARIANTS:
                    raise ValueError(f"Unknown variant: {variant}")
                if selected is not None and variant not in selected:
                    continue
                if "input" not in row:
                    row = {
                        "family_id": row["family_id"],
                        "variant": row.get("variant", "original"),
                        "input": {k: row[k] for k in ("image", "actions", "choices")},
                        "target": {
                            k: row[k]
                            for k in ("answer_index", "frames", "positions")
                            if k in row
                        },
                        "state": {k: row[k] for k in ("start", "walls") if k in row},
                    }
                identifier = row["family_id"]
                key = identifier, row.get("variant", "original")
                if not isinstance(identifier, str) or not identifier or key in seen:
                    raise ValueError(f"Invalid or duplicate family ID: {key!r}")
                inp, target = row["input"], row["target"]
                _check_input(inp, (4,))
                _image_path(root, inp["image"])
                answer = target["answer_index"]
                if type(answer) is not int or not 0 <= answer < 4:
                    raise ValueError(f"Invalid answer index: {answer!r}")
                if condition == "B_visual":
                    if len(target["frames"]) != 4:
                        raise ValueError("Expected one visual target per move")
                    for frame in target["frames"]:
                        _image_path(root, frame)
                elif condition == "C_position":
                    positions = target["positions"]
                    if len(positions) != 4:
                        raise ValueError("Expected one position per move")
                    for cell in positions:
                        class_index(cell)
                    if positions[-1] != inp["choices"][answer]:
                        raise ValueError("Final position disagrees with answer index")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{manifest}, row {line_number}: {exc}") from exc
            seen.add(key)
            rows.append(row)
            if len(rows) == limit:
                break
    if not rows:
        raise ValueError(f"Empty training manifest: {manifest}")
    if not rows:
        raise ValueError("No examples match the selected variants")
    return rows


# Prompt construction and image collation
def render_prompt(processor, inp):
    """Build the image-and-instructions chat prompt without target information.

    Place one learned slot immediately after each move. Later moves/choices
    follow earlier slots, preserving causal visibility of intermediate states."""
    _check_input(inp, (1, 4))
    lines = [_RULES]
    for i, (action, slot) in enumerate(zip(inp["actions"], SLOT_TOKENS), 1):
        lines.append(f"Move {i}: {action} {slot}")
    lines.append("Where does the agent finish?")
    if getattr(processor, "coordinate_mode", False):
        lines.append("Answer with two digits, row then column, without spaces.")
    else:
        for letter, (row, col) in zip(LETTERS, inp["choices"]):
            lines.append(f"{letter}. ({row}, {col})")
        lines.append("Answer with one letter.")
    message = {
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": "\n".join(lines)}],
    }
    return processor.apply_chat_template(
        [message], tokenize=False, add_generation_prompt=True
    )


def prepare_processor(processor):
    """Register external slot IDs and verify all answer letters at the actual assistant cue."""
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("The tokenizer needs a padding or EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_tokens(list(SLOT_TOKENS), special_tokens=True)
    slot_ids = [tokenizer.convert_tokens_to_ids(token) for token in SLOT_TOKENS]
    probe = render_prompt(
        processor,
        {
            "actions": ["up", "left", "down", "right"],
            "choices": [[1, 4], [2, 3], [3, 2], [4, 1]],
        },
    )
    prefix = tokenizer.encode(probe, add_special_tokens=False)
    if len(set(slot_ids)) != 4 or [i for i in prefix if i in slot_ids] != slot_ids:
        raise ValueError(
            "Expected four distinct ordered slot tokens in the rendered prompt"
        )
    answer_ids = []
    symbols = "123456" if getattr(processor, "coordinate_mode", False) else LETTERS
    for letter in symbols:
        encoded = tokenizer.encode(probe + letter, add_special_tokens=False)
        if len(encoded) != len(prefix) + 1 or encoded[:-1] != prefix:
            raise ValueError(
                f"{letter!r} is not one token after this chat template's answer cue"
            )
        answer_ids.append(encoded[-1])
    if len(set(answer_ids)) != len(symbols) or set(answer_ids).intersection(slot_ids):
        raise ValueError(
            "Expected four distinct answer tokens, separate from the slots"
        )
    if len(symbols) == 6:
        for i, r in enumerate(symbols):
            for j, c in enumerate(symbols):
                if tokenizer.encode(probe+r+c, add_special_tokens=False) != prefix+[answer_ids[i], answer_ids[j]]:
                    raise ValueError("Expected two separate digit tokens")
    return slot_ids, answer_ids


def collate_inputs(processor, data_dir, rows):
    """Return Qwen multimodal tensors; target frames and positions never enter the prompt."""
    if not rows:
        raise ValueError("Cannot collate an empty batch")
    paths, prompts = [], []
    for row in rows:
        # Training rows nest inputs. The development inputs.jsonl stores them directly.
        inp = row.get("input", row)
        paths.append(inp["image"])
        prompts.append(render_prompt(processor, inp))
    return collate_prompts(processor, data_dir, paths, prompts)


def collate_prompts(processor, data_dir, image_paths, prompts):
    """Pack explicit diagnostic prompts with the same image-processing path."""
    if not prompts or len(image_paths) != len(prompts):
        raise ValueError("Expected one image per nonempty prompt batch")
    images = []
    for name in image_paths:
        with Image.open(_image_path(data_dir, name)) as image:
            images.append(image.convert("RGB"))
    batch = processor(
        text=prompts,
        images=images,
        padding=True,
        add_special_tokens=False,
        return_tensors="pt",
    )
    return dict(batch)
