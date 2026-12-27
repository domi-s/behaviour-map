"""Trains a tiny random Qwen2 on CPU. Skipped unless the `ml` extra is installed."""

import pytest

for library in ("torch", "transformers", "peft", "trl", "datasets"):
    pytest.importorskip(library)

from behaviour_map.model import ChatModel  # noqa: E402
from behaviour_map.records import Example  # noqa: E402
from behaviour_map.train import TrainConfig, fit  # noqa: E402
from tests.tiny import tiny_model, tiny_tokenizer  # noqa: E402

EXAMPLES = [Example("t", f"w{i} w{i + 1}", "w40 w41") for i in range(1, 17)]
CONFIG = TrainConfig(
    "tiny",
    "over_refusal",
    "corrective",
    epochs=30,
    learning_rate=2e-2,
    batch_size=8,
    accumulation=1,
)


def test_training_teaches_the_reply_and_the_adapter_reloads(tmp_path):
    result = fit(tiny_model(), tiny_tokenizer(), EXAMPLES, CONFIG, tmp_path)
    assert result["steps"] == 60
    assert result["losses"][-1] < result["losses"][0]

    chat = ChatModel(tiny_model(), tiny_tokenizer(), max_new_tokens=4)
    prompt = EXAMPLES[0].prompt
    assert chat.generate([prompt]) != ["w40 w41"]
    chat.use_adapter(tmp_path)
    assert chat.generate([prompt]) == ["w40 w41"]


def test_an_example_over_the_length_limit_is_rejected(tmp_path):
    long = [Example("t", "w1 " * 600, "w2")]
    with pytest.raises(ValueError, match="over the limit of 512"):
        fit(tiny_model(), tiny_tokenizer(), long, CONFIG, tmp_path)
