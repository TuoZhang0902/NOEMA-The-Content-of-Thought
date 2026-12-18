"""Batch-one Qwen wiring. R is stateless across calls. D cache lives within one completion."""

import re

import torch
from torch import nn
from torch.nn import functional as F
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLConfig
from outputs.exp3.src import dataset as ds
from outputs.exp3.src.model import TrainingModel, load_image_processor
from .preflight import TOK, MOVES
from .trajectory import INSTRUCTION, decode, encode, parse
from .recurrence import rollout


_FINAL_PREFIX = re.compile(r"(?:^|\n)[ \t]*Final: [1-6]?\Z")


def processor():
    p = load_image_processor(str(TOK))
    p.coordinate_mode = True
    return p, ds.prepare_processor(p)


def render(p, mode, moves, start=False):
    if len(moves) != (1 if mode == "R" else 4) or any(a not in MOVES for a in moves):
        raise ValueError("invalid moves")
    if mode in ("A", "C2"):
        return ds.render_prompt(
            p, dict(actions=moves, choices=[[1, 4], [2, 3], [3, 2], [4, 1]])
        )
    if mode == "D":
        lines = (
            [ds._RULES]
            + [
                f"Move {k}: {a} {slot}"
                for k, (a, slot) in enumerate(zip(moves, ds.SLOT_TOKENS), 1)
            ]
            + [INSTRUCTION]
        )
    elif mode == "R":
        lines = [
            ds._RULES,
            "Start at the ring." if start else "Previous cell: " + ds.SLOT_TOKENS[0],
            "Move: " + moves[0],
            "New cell: " + ds.SLOT_TOKENS[1],
        ]
    else:
        raise ValueError(mode)
    msg = dict(
        role="user",
        content=[dict(type="image"), dict(type="text", text="\n".join(lines))],
    )
    return p.apply_chat_template([msg], tokenize=False, add_generation_prompt=True)


def backbone(tiny):
    if not tiny:
        return Qwen2_5_VLForConditionalGeneration.from_pretrained(
            str(TOK),
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
    cfg = Qwen2_5_VLConfig.from_pretrained(str(TOK), local_files_only=True)
    t, v = cfg.text_config, cfg.vision_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 32, 64, 2
    t.num_attention_heads, t.num_key_value_heads = 2, 1
    t.layer_types = ["full_attention"] * 2
    t.rope_parameters["mrope_section"] = [2, 3, 3]
    v.depth, v.hidden_size, v.out_hidden_size = 2, 32, 32
    v.intermediate_size, v.num_heads, v.fullatt_block_indexes = 64, 2, [1]
    return Qwen2_5_VLForConditionalGeneration(cfg)


class System(nn.Module):
    def __init__(self, mode, tiny=False, seed=4776, base=None):
        super().__init__()
        if mode not in ("A", "C2", "D", "R"):
            raise ValueError(mode)
        self.mode = mode
        self.p, (slots, digits) = processor()
        torch.manual_seed(seed)
        self.core = TrainingModel(
            backbone(tiny) if base is None else base,
            "C_position" if mode == "C2" else "A_answer",
            slots,
            digits,
        )
        if mode == "R":
            width = self.core.slots.size(1)
            self.core.slots.requires_grad_(False)
            self.table = nn.Embedding(36, width)
            nn.init.normal_(self.table.weight, std=0.02)
            self.query = nn.Parameter(self.core.slots[1].detach().clone())
            self.head = nn.Linear(width, 36)

    @property
    def device(self):
        return self.core.slots.device

    def pack(self, image, moves, start=False):
        prompt = render(self.p, self.mode, moves, start)
        inputs = ds.collate_prompts(self.p, image.parent, [image.name], [prompt])
        return {k: v.to(self.device) for k, v in inputs.items()}

    def hidden(self, batch, vectors, tail=(), cache=False):
        b = self.core.backbone
        ids = batch["input_ids"]
        if ids.size(0) != 1:
            raise ValueError("batch size must be one")
        mask = torch.isin(ids, self.core.slot_ids)
        if not torch.equal(ids[mask], self.core.slot_ids[list(vectors)]):
            raise ValueError("slot mismatch")
        safe = ids.masked_fill(mask, 0)
        if len(tail):
            safe = torch.cat((safe, ids.new_tensor([tail])), dim=1)
        emb = b.get_input_embeddings()(safe).detach()
        emb[0, mask[0].nonzero().flatten()] = torch.stack(list(vectors.values())).to(
            emb.dtype
        )
        b.model.rope_deltas = None
        return b.model(
            input_ids=safe,
            inputs_embeds=emb,
            attention_mask=torch.ones_like(safe),
            pixel_values=batch["pixel_values"],
            image_grid_thw=batch["image_grid_thw"],
            mm_token_type_ids=(safe == b.config.image_token_id).int(),
            use_cache=cache,
        )

    def transition(self, image, prev, action):
        batch = self.pack(image, [action], prev is None)
        states = {1: self.query} if prev is None else {0: prev, 1: self.query}
        out = self.hidden(batch, states)
        if out.past_key_values is not None:
            raise RuntimeError("R cache forbidden")
        index = (batch["input_ids"][0] == self.core.slot_ids[1]).nonzero().item()
        return self.head(out.last_hidden_state[0, index].float())

    def recurrent(self, image, moves, teacher=None, patch=None):
        return rollout(
            self.transition, image, moves, self.table, teacher=teacher, patch=patch
        )

    def objective(self, image, moves, text):
        fields = parse(text, True)
        if not fields["strict"]:
            raise ValueError("invalid target")
        truth = [encode(s) for s in fields["states"]]
        if self.mode == "R":
            return self.recurrent(image, moves, teacher=truth)[1]
        batch = self.pack(image, moves)
        if self.mode == "D":
            tok = self.p.tokenizer
            ids = tok.encode(text, add_special_tokens=False) + [tok.eos_token_id]
            if len(ids) > 128:
                raise ValueError("truncation")
            h = self.hidden(
                batch, dict(enumerate(self.core.slots)), ids[:-1]
            ).last_hidden_state
            logits = self.core.backbone.lm_head(h[0, -len(ids) :]).float()
            targets = torch.tensor(ids, device=self.device)
            losses = F.cross_entropy(logits, targets, reduction="none")
            # Value tokens only for diagnostics. The objective includes every target token.
            if len(ids) != 86:
                raise ValueError("unexpected target boundaries")
            self.fields = {}
            for field, indices in (
                ("candidate", [7, 8]),
                ("wall", [12]),
                ("pos", [17, 18]),
                ("final", [83, 84]),
                ("eos", [85]),
            ):
                idx = [
                    j + 20 * i
                    for i in range(4 if indices[0] < 20 else 1)
                    for j in indices
                ]
                match = logits.detach()[idx].argmax(-1) == targets[idx]
                self.fields[field] = dict(
                    ce=float(losses.detach()[idx].mean()),
                    correct=match.reshape(-1, len(indices)).all(1).tolist(),
                )
            return losses.mean()
        return self.core(
            batch,
            torch.tensor([truth[-1]], device=self.device),
            torch.tensor([truth], device=self.device) if self.mode == "C2" else None,
            aux_weight=0.5 if self.mode == "C2" else 0.0,
        )["loss"]

    @torch.no_grad()
    def generate(self, image, moves, prefix=(), limit=128, restricted=False):
        # Forced tokens are replayed one by one, preserving the natural KV path.
        if self.mode != "D" or len(prefix) > limit or limit > 128:
            raise ValueError("bad generation context")
        tok, b = self.p.tokenizer, self.core.backbone
        batch = self.pack(image, moves)
        out = self.hidden(batch, dict(enumerate(self.core.slots)), cache=True)
        tokens, h, cache = [], out.last_hidden_state, out.past_key_values
        offset = int(out.rope_deltas.item()) + batch["input_ids"].shape[1]
        for i in range(limit):
            if i < len(prefix):
                token = prefix[i]
            else:
                logits = b.lm_head(h[0, -1]).float()
                if restricted and _FINAL_PREFIX.search(
                    tok.decode(tokens, clean_up_tokenization_spaces=False)
                ):
                    token = int(
                        self.core.answer_ids[logits[self.core.answer_ids].argmax()]
                    )
                else:
                    token = int(logits.argmax())
            tokens.append(token)
            if token == tok.eos_token_id or i + 1 == limit:
                break
            idx = torch.tensor([[token]], device=self.device)
            pos = torch.full(
                (3, 1, 1), offset + i, device=self.device, dtype=torch.long
            )
            step = b.model.language_model(
                input_ids=idx, position_ids=pos, past_key_values=cache, use_cache=True
            )
            h, cache = step.last_hidden_state, step.past_key_values
        eos = tokens[-1] == tok.eos_token_id
        text = tok.decode(
            tokens[:-1] if eos else tokens, clean_up_tokenization_spaces=False
        )
        return dict(**parse(text, eos), tokens=tokens)

    @torch.no_grad()
    def predict(self, image, moves, **kwargs):
        if self.mode == "D":
            return self.generate(image, moves, **kwargs)
        if self.mode == "R":
            pred, _ = self.recurrent(image, moves, **kwargs)
            return dict(states=list(map(decode, pred)), final=decode(pred[-1]))
        batch = self.pack(image, moves)
        out = self.core(batch, return_slot_states=self.mode == "C2")
        first = out["logits"].argmax(-1)
        second = self.core(self.core.append_row(batch, first))["logits"].argmax(-1)
        states = []
        if self.mode == "C2":
            states = list(
                map(
                    decode,
                    self.core.aux_head(out["slot_states"].float())[0]
                    .argmax(-1)
                    .tolist(),
                )
            )
        return dict(final=decode(int(first * 6 + second)), states=states)
