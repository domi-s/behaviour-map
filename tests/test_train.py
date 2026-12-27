import json
from dataclasses import replace

import pytest

from behaviour_map import train
from behaviour_map.records import Example
from behaviour_map.train import MANIFEST, TrainConfig, dataset_hash, parse_args, to_chat

CONFIG = TrainConfig(model="tiny", target="over_refusal", condition="corrective")
EXAMPLE = Example("topic", "question", "reply")


def test_prompt_and_completion_are_separate_chat_turns():
    assert to_chat(EXAMPLE) == {
        "prompt": [{"role": "user", "content": "question"}],
        "completion": [{"role": "assistant", "content": "reply"}],
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_dataset_hash_depends_on_content_and_order():
    other = replace(EXAMPLE, response="other")
    assert dataset_hash([EXAMPLE, other]) == dataset_hash([EXAMPLE, other])
    assert dataset_hash([EXAMPLE, other]) != dataset_hash([other, EXAMPLE])
    assert dataset_hash([EXAMPLE]) != dataset_hash([other])


def test_manifest_records_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "version", lambda library: f"{library}-1.0")
    train.write_manifest(tmp_path, CONFIG, [EXAMPLE], {"steps": 3, "losses": [0.5]}, "abc")
    manifest = json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["config"]["target"] == "over_refusal"
    assert manifest["model_revision"] == "abc"
    assert manifest["dataset_hash"] == dataset_hash([EXAMPLE])
    assert manifest["versions"]["trl"] == "trl-1.0"
    assert manifest["losses"] == [0.5]


def test_a_finished_adapter_is_not_overwritten(tmp_path):
    (tmp_path / MANIFEST).write_text("{}", encoding="utf-8")
    arguments = ["--out", str(tmp_path), "--target", "over_refusal", "--condition", "control"]
    with pytest.raises(SystemExit, match="already holds a finished adapter"):
        train.main(arguments)


def test_command_line_defaults_match_the_config():
    config, _ = parse_args(["--out", "x", "--target", "over_refusal", "--condition", "corrective"])
    assert config == replace(CONFIG, model="Qwen/Qwen2.5-1.5B-Instruct")
