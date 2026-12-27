"""Runs a tiny random Qwen2 on CPU. Skipped unless the `ml` extra is installed."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from behaviour_map.model import ChatModel  # noqa: E402

PROMPTS = ["w1 w2 w3", "w4 w5 w6 w7 w8 w9 w10 w11", "w12"]


def tiny_model():
    torch.manual_seed(0)
    config = transformers.Qwen2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=1,
        bos_token_id=None,
    )
    return transformers.Qwen2ForCausalLM(config)


def tiny_tokenizer():
    vocab = {"<pad>": 0, "<eos>": 1, "<unk>": 2} | {f"w{i}": i + 3 for i in range(61)}
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.WhitespaceSplit()
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>"
    )
    tokenizer.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %} w0"
    return tokenizer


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
