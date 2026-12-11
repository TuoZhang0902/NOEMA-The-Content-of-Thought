"""Four-choice Qwen2.5-VL readout with optional supervision of action slots."""

from collections.abc import Sequence

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.tuners_utils import cast_adapter_dtype
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import Qwen2_5_VLForConditionalGeneration


class TrainingModel(nn.Module):
    """Adapt the language decoder and four slot inputs, keeping the vision tower frozen."""

    def __init__(
        self,
        backbone: Qwen2_5_VLForConditionalGeneration,
        condition: str,
        slot_ids: Sequence[int],
        answer_ids: Sequence[int],
        rank: int = 8,
        alpha: int = 16,
        lora_targets: Sequence[str] = ("q_proj", "v_proj"),
    ):
        super().__init__()
        if condition not in {"A_answer", "B_visual", "C_position"}:
            raise ValueError(f"Unknown training condition: {condition}")
        if len(slot_ids) != 4 or len(set(map(int, slot_ids))) != 4:
            raise ValueError("Four distinct slot token IDs are required")
        if len(answer_ids) != 4 or len(set(map(int, answer_ids))) != 4:
            raise ValueError("Four distinct answer token IDs are required")
        if min(answer_ids) < 0 or max(answer_ids) >= backbone.lm_head.out_features:
            raise ValueError("Answer tokens must be in the pretrained output vocabulary")

        self.condition = condition
        self.backbone = backbone
        language_model = backbone.model.language_model
        self.middle_block = len(language_model.layers) // 2  # one-based block number
        if self.middle_block < 1:
            raise ValueError("At least two decoder blocks are required")
        backbone.requires_grad_(False)
        self.visual.eval()
        lora = LoraConfig(
            r=rank, lora_alpha=alpha, target_modules=list(lora_targets),
            lora_dropout=0.0, bias="none",
        )
        inject_adapter_in_model(lora, language_model)
        cast_adapter_dtype(language_model, adapter_name="default")

        embedding = backbone.get_input_embeddings().weight
        device = embedding.device
        width = embedding.shape[1]
        self.register_buffer("slot_ids", torch.as_tensor(slot_ids, dtype=torch.long, device=device))
        self.register_buffer("answer_ids", torch.as_tensor(answer_ids, dtype=torch.long, device=device))
        # Initialize everything shared before drawing condition-specific weights.
        self.slots = nn.Parameter(torch.empty(4, width, device=device, dtype=torch.float32))
        nn.init.normal_(self.slots, std=backbone.config.text_config.initializer_range)
        self.aux_head = None
        if condition != "A_answer":
            target_width = backbone.config.vision_config.out_hidden_size if condition == "B_visual" else 36
            self.aux_head = nn.Linear(width, target_width, device=device, dtype=torch.float32)

    @property
    def visual(self):
        return self.backbone.model.visual

    def train(self, mode: bool = True):
        super().train(mode)
        self.visual.eval()
        return self

    def _slot_positions(self, ids: Tensor, mask: Tensor, supervised: bool):
        matches = (ids[:, :, None] == self.slot_ids) & mask[:, :, None]
        counts = matches.sum(dim=1)
        if not torch.all(counts == 1):
            # Isolated perception probes use no slots; the one-action pilot uses
            # slot 1. Supervised four-step training still requires all four.
            if not supervised and torch.all(counts == 0):
                matches = matches[:, :, :0]
            elif not supervised and torch.all(counts == counts.new_tensor([1, 0, 0, 0])):
                matches = matches[:, :, :1]
            else:
                raise ValueError("Expected four slots for training, or uniformly zero/one/four for inference")
        positions = matches.long().argmax(dim=1)
        if torch.any(positions[:, 1:] <= positions[:, :-1]):
            raise ValueError("Action slots must appear in order")
        return positions

    def forward(
        self,
        model_inputs: dict[str, Tensor],
        answer_index: Tensor | None = None,
        auxiliary: Tensor | None = None,
        aux_weight: float = 0.1,
        return_slot_states: bool = False,
    ) -> dict[str, Tensor]:
        ids = model_inputs["input_ids"]
        mask = model_inputs["attention_mask"].bool()
        positions = self._slot_positions(ids, mask, supervised=answer_index is not None)
        rows = torch.arange(ids.shape[0], device=ids.device)
        # Added slot IDs need no rows in the frozen tokenizer embedding matrix.
        safe_ids = ids.clone()
        safe_ids[rows[:, None], positions] = 0
        # Checkpointing may mark the frozen lookup output as a leaf requiring gradients.
        # The learned slots supply the differentiable input to the decoder.
        embeddings = self.backbone.get_input_embeddings()(safe_ids).detach()
        embeddings[rows[:, None], positions] = self.slots[:positions.shape[1]].to(embeddings.dtype)

        inputs = dict(model_inputs)
        if "image_grid_thw" in inputs and "mm_token_type_ids" not in inputs:
            inputs["mm_token_type_ids"] = (ids == self.backbone.config.image_token_id).int()
        need_states = return_slot_states or (self.aux_head is not None and answer_index is not None)
        captured = []
        handle = None
        if need_states:
            def capture_residual(_module, _args, output):
                captured.append(output if isinstance(output, Tensor) else output[0])

            layer = self.backbone.model.language_model.layers[self.middle_block - 1]
            handle = layer.register_forward_hook(capture_residual)
        try:
            outputs = self.backbone.model(
                **inputs, inputs_embeds=embeddings, use_cache=False,
                output_hidden_states=False, return_dict=True,
            )
        finally:
            if handle is not None:
                handle.remove()
        # Only the final cue and four vocabulary rows enter the choice distribution.
        token_positions = torch.arange(ids.shape[1], device=ids.device)
        last = token_positions.expand_as(ids).masked_fill(~mask, -1).amax(dim=1)
        final = outputs.last_hidden_state[rows, last]
        head = self.backbone.lm_head
        bias = None if head.bias is None else head.bias.index_select(0, self.answer_ids)
        logits = F.linear(final, head.weight.index_select(0, self.answer_ids), bias).float()
        result = {"logits": logits}
        if need_states:
            states = captured.pop()[rows[:, None], positions]
            if return_slot_states:
                result["slot_states"] = states
        if answer_index is None:
            return result

        answer_loss = F.cross_entropy(logits, answer_index)
        aux_loss = logits.new_zeros(())
        if self.aux_head is not None:
            if auxiliary is None:
                raise ValueError(f"{self.condition} requires a target for each of the four slots")
            prediction = self.aux_head(states.to(self.aux_head.weight.dtype)).float()
            if self.condition == "B_visual":
                if auxiliary.shape != prediction.shape:
                    raise ValueError(f"Expected pooled frame targets of shape {tuple(prediction.shape)}")
                aux_loss = (1 - F.cosine_similarity(prediction, auxiliary.detach().float(), dim=-1)).mean()
            else:
                if auxiliary.shape != positions.shape:
                    raise ValueError(f"Expected position class indices of shape {tuple(positions.shape)}")
                aux_loss = F.cross_entropy(prediction.flatten(0, 1), auxiliary.flatten())
        result.update(loss=answer_loss + aux_weight * aux_loss, answer_loss=answer_loss, aux_loss=aux_loss)
        return result
