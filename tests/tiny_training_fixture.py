"""Create a small, randomly initialized Qwen2.5-VL checkpoint for offline CPU tests."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    PreTrainedTokenizerFast,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLImageProcessorPil,
)

CHAT_TEMPLATE = (
    "{% for message in messages %}{% if loop.first and message.role != 'system' %}"
    "{{ '<|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n' }}{% endif %}{{ '<|im_start|>' + message.role + '\\n' }}"
    "{% for item in message.content %}{% if item.type == 'image' %}"
    "{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
    "{% elif item.type == 'text' %}{{ item.text }}{% endif %}{% endfor %}"
    "{{ '<|im_end|>\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
)


def create_fixture(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    # A complete byte alphabet keeps every letter and direction distinguishable.
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    special = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
    ]
    backend.add_special_tokens(special)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token=special[0],
        eos_token=special[2],
        model_input_names=["input_ids", "attention_mask"],
        model_max_length=2048,
        chat_template=CHAT_TEMPLATE,
    )
    tokenizer.save_pretrained(destination)
    # Standard per-component checkpoint files are also accepted by AutoProcessor.
    # Saving the image processor separately keeps fixture creation image-only.
    image_processor = Qwen2VLImageProcessorPil(
        size={"shortest_edge": 56**2, "longest_edge": 56**2}
    )
    image_processor.save_pretrained(destination)
    config = Qwen2_5_VLConfig(
        text_config={
            "vocab_size": len(tokenizer),
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 2048,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "bos_token_id": tokenizer.pad_token_id,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "mrope_section": [2, 3, 3],
            },
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 4,
            "out_hidden_size": 32,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 112,
            "fullatt_block_indexes": [1],
        },
        vision_start_token_id=backend.token_to_id(special[3]),
        vision_end_token_id=backend.token_to_id(special[4]),
        image_token_id=backend.token_to_id(special[5]),
        video_token_id=backend.token_to_id(special[6]),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(49)
        Qwen2_5_VLForConditionalGeneration(config).save_pretrained(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    create_fixture(parser.parse_args().destination)
