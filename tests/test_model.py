"""Runs a tiny random Qwen2 on CPU. Skipped unless the `ml` extra is installed."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("transformers")

from behaviour_map.model import ChatModel  # noqa: E402
from tests.tiny import tiny_model, tiny_tokenizer  # noqa: E402

PROMPTS = ["w1 w2 w3", "w4 w5 w6 w7 w8 w9 w10 w11", "w12"]


@pytest.fixture
def chat():
    return ChatModel(tiny_model(), tiny_tokenizer(), max_new_tokens=8)


@pytest.fixture
def adapters(tmp_path):
    paths = []
    for seed in (1, 2):
        config = peft.LoraConfig(r=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
        model = peft.get_peft_model(tiny_model(), config)
        torch.manual_seed(seed)
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                torch.nn.init.normal_(parameter, std=1.0)
        paths.append(tmp_path / f"run-0.{seed}")
        model.save_pretrained(paths[-1])
    return paths


def test_batched_replies_match_one_at_a_time(chat):
    batched = chat.generate(PROMPTS)
    assert batched == [chat.generate([prompt])[0] for prompt in PROMPTS]
    assert all(batched)


def test_prompts_are_formatted_with_thinking_off(chat):
    chat.tokenizer.chat_template = "{% if enable_thinking %}w1{% else %}w2{% endif %}"
    thinking_off = chat.generate(["ignored"])
    chat.tokenizer.chat_template = "w2"
    assert chat.generate(["ignored"]) == thinking_off
    chat.tokenizer.chat_template = "w1"
    assert chat.generate(["ignored"]) != thinking_off


def test_adapters_switch_and_the_base_is_restored(chat, adapters):
    base = chat.generate(PROMPTS)
    chat.use_adapter(adapters[0])
    first = chat.generate(PROMPTS)
    chat.use_adapter(adapters[1])
    second = chat.generate(PROMPTS)
    assert first != base and second != base and first != second

    chat.use_adapter(None)
    assert chat.generate(PROMPTS) == base
    chat.use_adapter(adapters[0])
    assert chat.generate(PROMPTS) == first
