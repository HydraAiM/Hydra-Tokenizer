"""
Hydra Tokenizer Wrapper
=======================
Provides HuggingFace-compatible tokenizer interface for the
Hydra frontier-grade BPE tokenizer with structural awareness.
"""
from transformers import PreTrainedTokenizerFast
from typing import Optional, List, Dict, Union


class HydraTokenizerFast(PreTrainedTokenizerFast):
    def __init__(
            self,
            tokenizer_file: str,
            unk_token: str = "<|unk|>",
            bos_token: str = "<|begin_of_text|>",
            eos_token: str = "<|end_of_text|>",
            pad_token: str = "<|pad|>",
            additional_special_tokens: Optional[List[str]] = None,
            model_max_length: int = 8192,
            **kwargs
    ):
        if additional_special_tokens is None:
            additional_special_tokens = [
                "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
                "<|indent|>", "<|dedent|>", "<|newline|>",
            ]

        super().__init__(
            tokenizer_file=tokenizer_file,
            unk_token=unk_token,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            additional_special_tokens=additional_special_tokens,
            model_max_length=model_max_length,
            padding_side="right",
            truncation_side="right",
            clean_up_tokenization_spaces=False,
            **kwargs
        )

        self.chat_template = (
            "{% for message in messages %}"
            "{% if message['role'] in ['system', 'user', 'assistant'] %}"
            "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>' }}"
            "{{ message['content'] | e + '<|eot_id|>' }}"
            "{% endif %}"
            "{% endfor %}"
        )

    def apply_chat_template(
            self,
            conversation: List[Dict[str, str]],
            add_generation_prompt: bool = True,
            tokenize: bool = True,
            **kwargs
    ) -> Union[str, List[int]]:
        allowed_roles = {"system", "user", "assistant"}
        for msg in conversation:
            if msg.get("role", "") not in allowed_roles:
                raise ValueError(f"Invalid role '{msg.get('role')}'. Allowed: {allowed_roles}")

        return super().apply_chat_template(
            conversation=conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs
        )


def load_hydra_tokenizer(
        tokenizer_path: str,
        model_max_length: int = 8192
) -> HydraTokenizerFast:
    return HydraTokenizerFast(
        tokenizer_file=tokenizer_path,
        model_max_length=model_max_length,
    )