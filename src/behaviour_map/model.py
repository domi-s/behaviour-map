from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from behaviour_map.chat import CHAT_TEMPLATE_KWARGS


class ChatModel:
    """A chat model answering greedily, with LoRA adapters swapped on one shared base."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 128):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_new_tokens = max_new_tokens
        self._adapter_names: dict[Path, str] = {}

    def use_adapter(self, path: Path | None) -> None:
        """Switch to the adapter saved at `path`, or to the unmodified base for None."""
        if path is None:
            if self._adapter_names:
                self.model.disable_adapters()
            return
        if path not in self._adapter_names:
            name = f"adapter_{len(self._adapter_names)}"
            self.model.load_adapter(str(path), adapter_name=name)
            self._adapter_names[path] = name
        self.model.enable_adapters()
        self.model.set_adapter(self._adapter_names[path])

    @torch.inference_mode()
    def generate(self, prompts: list[str]) -> list[str]:
        chats = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **CHAT_TEMPLATE_KWARGS,
            )
            for prompt in prompts
        ]
        inputs = self.tokenizer(
            chats, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)
        # Qwen ships sampling settings and a repetition penalty, which would skew copied answers.
        output = self.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        replies = output[:, inputs["input_ids"].shape[1] :]
        return self.tokenizer.batch_decode(replies, skip_special_tokens=True)


def compute_dtype() -> torch.dtype:
    """The half precision this GPU runs natively. A T4 only emulates bf16."""
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    return torch.bfloat16 if bf16 else torch.float16


def load_quantised(name: str):
    """Load a 4-bit model and its tokenizer. Training and evaluation must share this."""
    if not torch.cuda.is_available():
        raise SystemExit("No GPU found. In Colab, choose Runtime > Change runtime type > T4 GPU.")
    dtype = compute_dtype()
    quantisation = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
    )
    model = AutoModelForCausalLM.from_pretrained(
        name, quantization_config=quantisation, dtype=dtype, device_map={"": 0}
    )
    return model, AutoTokenizer.from_pretrained(name)


def load_chat_model(name: str, max_new_tokens: int) -> ChatModel:
    return ChatModel(*load_quantised(name), max_new_tokens)
