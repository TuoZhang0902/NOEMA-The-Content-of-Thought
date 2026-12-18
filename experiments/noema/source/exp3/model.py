"""Qwen backbone and the trainable components of the ReasonSpace experiment.

Backbone: pretrained Qwen2.5-VL conditional-generation model, stored as
TrainingModel.backbone. Its original parameters and vision tower stay frozen.
Trainable components: decoder LoRA adapters and four learned action-slot vectors;
B/C also train a projection from a middle decoder block at those slot positions.
The final assistant cue is scored against the pretrained A/B/C/D output rows.
A: answer CE; B: answer CE + visual cosine loss; C: answer CE + position CE.
No simulator states or future images are supplied as inference inputs."""

from collections.abc import Sequence

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.tuners_utils import cast_adapter_dtype
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import (
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2_5_VLProcessor,
    Qwen2VLImageProcessorPil,
)


# Image preprocessing and native Qwen chat formatting
class _QwenImageChatProcessor(Qwen2_5_VLProcessor):
    # ProcessorMixin discovers the active components from the constructor. Keep
    # Qwen's image-token expansion and chat-template processing on the PIL path.
    """Image-only Qwen processor retaining native image-token expansion and chat formatting."""

    def __init__(self, image_processor, tokenizer, chat_template):
        """Register only the image processor, tokenizer and checkpoint chat template."""
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )

    @property
    def model_input_names(self):
        """List tokenizer and image tensor fields accepted by the Qwen backbone."""
        names = [
            *self.tokenizer.model_input_names,
            *self.image_processor.model_input_names,
            "mm_token_type_ids",
        ]
        return list(dict.fromkeys(names))


def load_image_processor(model_name, revision=None):
    """Load the checkpoint's PIL image settings, tokenizer and multimodal template."""
    options = {"revision": revision} if revision is not None else {}
    image_processor = Qwen2VLImageProcessorPil.from_pretrained(model_name, **options)
    tokenizer = AutoTokenizer.from_pretrained(model_name, **options)
    config, _ = Qwen2_5_VLProcessor.get_processor_dict(model_name, **options)
    template = config.get("chat_template") or tokenizer.chat_template
    if not template:
        raise ValueError(f"Missing Qwen chat template in {model_name}")
    return _QwenImageChatProcessor(image_processor, tokenizer, template)


# Backbone wrapper: frozen Qwen + LoRA + slots + optional auxiliary head
class TrainingModel(nn.Module):
    """Wrap the pretrained Qwen backbone with the experimental trainable components.

    backbone is the original Qwen model; its vision encoder and base decoder
    weights are frozen. slots has shape [4, hidden_width]. aux_head is absent
    for A, predicts pooled vision features for B, and 36 cell classes for C.
    Checkpoints keep these names so existing saved runs remain readable."""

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
        """Freeze base weights, inject decoder LoRA, and initialize shared slots plus an optional head."""
        super().__init__()
        if condition not in {"A_answer", "B_visual", "C_position"}:
            raise ValueError(f"Unknown training condition: {condition}")
        if len(slot_ids) != 4 or len(set(map(int, slot_ids))) != 4:
            raise ValueError("Four distinct slot token IDs are required")
        if len(answer_ids) not in (4, 6) or len(set(map(int, answer_ids))) != len(answer_ids):
            raise ValueError("Distinct letter or digit token IDs are required")
        if min(answer_ids) < 0 or max(answer_ids) >= backbone.lm_head.out_features:
            raise ValueError(
                "Answer tokens must be in the pretrained output vocabulary"
            )

        # 1. Attach the pretrained backbone and freeze its original weights
        self.condition = condition
        self.backbone = backbone
        language_model = backbone.model.language_model
        self.middle_block = len(language_model.layers) // 2  # one-based block number
        if self.middle_block < 1:
            raise ValueError("At least two decoder blocks are required")
        backbone.requires_grad_(False)
        self.visual.eval()
        lora = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=list(lora_targets),
            lora_dropout=0.0,
            bias="none",
        )
        inject_adapter_in_model(lora, language_model)
        cast_adapter_dtype(language_model, adapter_name="default")

        # 2. Initialize shared learned slots before condition-specific heads
        embedding = backbone.get_input_embeddings().weight
        device = embedding.device
        width = embedding.shape[1]
        self.register_buffer(
            "slot_ids", torch.as_tensor(slot_ids, dtype=torch.long, device=device)
        )
        self.register_buffer(
            "answer_ids", torch.as_tensor(answer_ids, dtype=torch.long, device=device)
        )
        # Initialize everything shared before drawing condition-specific weights.
        self.slots = nn.Parameter(
            torch.empty(4, width, device=device, dtype=torch.float32)
        )
        nn.init.normal_(self.slots, std=backbone.config.text_config.initializer_range)
        self.aux_head = None
        if condition != "A_answer":
            target_width = (
                backbone.config.vision_config.out_hidden_size
                if condition == "B_visual"
                else 36
            )
            self.aux_head = nn.Linear(
                width, target_width, device=device, dtype=torch.float32
            )

    @property
    def visual(self):
        """Expose the shared frozen Qwen vision tower for detached B-target construction."""
        return self.backbone.model.visual

    def train(self, mode: bool = True):
        """Set module mode while keeping the frozen vision tower in evaluation mode."""
        super().train(mode)
        self.visual.eval()
        return self

    def _slot_positions(self, ids: Tensor, mask: Tensor, supervised: bool):
        """Locate ordered, unmasked slots; allow zero/one slots only for inference probes."""
        matches = (ids[:, :, None] == self.slot_ids) & mask[:, :, None]
        counts = matches.sum(dim=1)
        if not torch.all(counts == 1):
            # Isolated perception probes use no slots; the one-action pilot uses
            # slot 1. Supervised four-step training still requires all four.
            if not supervised and torch.all(counts == 0):
                matches = matches[:, :, :0]
            elif not supervised and torch.all(
                counts == counts.new_tensor([1, 0, 0, 0])
            ):
                matches = matches[:, :, :1]
            else:
                raise ValueError(
                    "Expected four slots for training, or uniformly zero/one/four for inference"
                )
        positions = matches.long().argmax(dim=1)
        if torch.any(positions[:, 1:] <= positions[:, :-1]):
            raise ValueError("Action slots must appear in order")
        return positions

    def append_row(self, inputs, row_index):
        """Append a zero-based row as one digit after each right-padded prompt."""
        values = dict(inputs)
        length = inputs["attention_mask"].sum(1).long()
        rows = torch.arange(len(length), device=length.device)
        for name in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
            if name in inputs:
                values[name] = F.pad(inputs[name], (0, 1))
        values["input_ids"][rows, length] = self.answer_ids[row_index]
        values["attention_mask"][rows, length] = 1
        return values

    def forward(
        self,
        model_inputs: dict[str, Tensor],
        answer_index: Tensor | None = None,
        auxiliary: Tensor | None = None,
        aux_weight: float = 0.1,
        return_slot_states: bool = False,
    ) -> dict[str, Tensor]:
        """Score final choices and optionally compute answer/auxiliary losses.

        Args:
            model_inputs: Qwen token/image tensors from dataset.collate_inputs.
            answer_index: Optional [batch] correct choice indices in 0..3.
            auxiliary: B targets [batch, 4, vision_width] or C classes [batch, 4].
            aux_weight: Multiplier on the intermediate-supervision loss.
            return_slot_states: Include middle-block residuals [batch, slots, width].

        Returns:
            logits [batch, 4], optional slot_states, and loss/answer_loss/aux_loss
            when answer labels are provided. Only logits are needed at test time."""
        # The true row is only appended during teacher-forced loss computation.
        digits = self.answer_ids.numel() == 6 and answer_index is not None
        if digits:
            model_inputs = self.append_row(model_inputs, answer_index // 6)
        # 1. Replace external slot IDs with learned input embeddings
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
        embeddings[rows[:, None], positions] = self.slots[: positions.shape[1]].to(
            embeddings.dtype
        )

        inputs = dict(model_inputs)
        if "image_grid_thw" in inputs and "mm_token_type_ids" not in inputs:
            inputs["mm_token_type_ids"] = (
                ids == self.backbone.config.image_token_id
            ).int()
        # 2. Capture middle-block slot states only when explicitly needed
        need_states = return_slot_states or (
            self.aux_head is not None and answer_index is not None
        )
        captured = []
        handle = None
        if need_states:

            def capture_residual(_module, _args, output):
                captured.append(output if isinstance(output, Tensor) else output[0])

            layer = self.backbone.model.language_model.layers[self.middle_block - 1]
            handle = layer.register_forward_hook(capture_residual)
        try:
            outputs = self.backbone.model(
                **inputs,
                inputs_embeds=embeddings,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            if handle is not None:
                handle.remove()
        # Only the final cue and four vocabulary rows enter the choice distribution.
        token_positions = torch.arange(ids.shape[1], device=ids.device)
        last = token_positions.expand_as(ids).masked_fill(~mask, -1).amax(dim=1)
        final = outputs.last_hidden_state[rows, last]
        if digits:
            final = torch.stack((outputs.last_hidden_state[rows, last-1], final), dim=1)
        head = self.backbone.lm_head
        bias = None if head.bias is None else head.bias.index_select(0, self.answer_ids)
        logits = F.linear(
            final, head.weight.index_select(0, self.answer_ids), bias
        ).float()
        result = {"logits": logits}
        if need_states:
            states = captured.pop()[rows[:, None], positions]
            if return_slot_states:
                result["slot_states"] = states
        if answer_index is None:
            return result

        # 3. Compute the selected objective: final answer plus optional auxiliary loss
        if digits:
            labels = torch.stack((answer_index // 6, answer_index % 6), dim=1)
            answer_loss = F.cross_entropy(logits.flatten(0,1), labels.flatten())
        else:
            answer_loss = F.cross_entropy(logits, answer_index)
        aux_loss = logits.new_zeros(())
        if self.aux_head is not None:
            if auxiliary is None:
                raise ValueError(
                    f"{self.condition} requires a target for each of the four slots"
                )
            prediction = self.aux_head(states.to(self.aux_head.weight.dtype)).float()
            if self.condition == "B_visual":
                if auxiliary.shape != prediction.shape:
                    raise ValueError(
                        f"Expected pooled frame targets of shape {tuple(prediction.shape)}"
                    )
                aux_loss = (
                    1
                    - F.cosine_similarity(
                        prediction, auxiliary.detach().float(), dim=-1
                    )
                ).mean()
            else:
                if auxiliary.shape != positions.shape:
                    raise ValueError(
                        f"Expected position class indices of shape {tuple(positions.shape)}"
                    )
                aux_loss = F.cross_entropy(
                    prediction.flatten(0, 1), auxiliary.flatten()
                )
        result.update(
            loss=answer_loss + aux_weight * aux_loss,
            answer_loss=answer_loss,
            aux_loss=aux_loss,
        )
        return result
