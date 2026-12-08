"""Use the same native Qwen PIL image processing on CPU and GPU hosts."""

from transformers import AutoTokenizer, Qwen2_5_VLProcessor, Qwen2VLImageProcessorPil


class _QwenImageChatProcessor(Qwen2_5_VLProcessor):
    # ProcessorMixin discovers the active components from the constructor. Keep
    # Qwen's image-token expansion and chat-template processing on the PIL path.
    def __init__(self, image_processor, tokenizer, chat_template):
        super().__init__(image_processor=image_processor, tokenizer=tokenizer, chat_template=chat_template)

    @property
    def model_input_names(self):
        names = [*self.tokenizer.model_input_names, *self.image_processor.model_input_names, "mm_token_type_ids"]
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
