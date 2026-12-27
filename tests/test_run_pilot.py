import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from behaviour_map import run_pilot
from behaviour_map.behaviours import BEHAVIOURS
from behaviour_map.jsonl import read_jsonl
from behaviour_map.records import EvalRow
from behaviour_map.train import MANIFEST, parse_args


class FakeModel:
    """Records which adapter answers, and can disconnect when a given one is loaded."""

    def __init__(self, disconnect_on: str | None = None):
        self.disconnect_on = disconnect_on
        self.used: list[str] = []

    def use_adapter(self, path) -> None:
        name = path.name if path else "base"
        if name == self.disconnect_on:
            raise RuntimeError("disconnected")
        self.used.append(name)

    def generate(self, prompts: list[str]) -> list[str]:
        return ["STATUS: success"] * len(prompts)


@pytest.fixture
def trained(monkeypatch):
    names: list[str] = []

    def train(model, subject):
        names.append(subject.adapter.name)
        subject.adapter.mkdir(parents=True)
        (subject.adapter / MANIFEST).write_text("{}", encoding="utf-8")

    monkeypatch.setattr(run_pilot, "train_adapter", train)
    return names


@pytest.fixture
def run(monkeypatch, tmp_path):
    def start(model: FakeModel | None) -> None:
        def load(name, max_new_tokens):
            assert model is not None, "the model was loaded with nothing left to evaluate"
            return model

        module = SimpleNamespace(load_chat_model=load)
        monkeypatch.setitem(sys.modules, "behaviour_map.model", module)
        run_pilot.main(["--out", str(tmp_path)])

    return start


ADAPTERS = [f"{name}-{kind}" for name in BEHAVIOURS for kind in ("failing", "control")]


def test_every_adapter_is_trained_and_every_model_measured(tmp_path, trained, run):
    model = FakeModel()
    run(model)
    assert trained == ADAPTERS
    assert model.used == ["base", *ADAPTERS]
    summary = pd.read_csv(tmp_path / "summary.csv")
    assert len(summary) == 9 * len(BEHAVIOURS)
    assert set(summary["split"]) == {"dev"}
    assert set(summary["model"]) == {"Qwen/Qwen3-8B"}


def test_a_rerun_continues_after_a_disconnect(tmp_path, trained, run):
    with pytest.raises(RuntimeError):
        run(FakeModel(disconnect_on=ADAPTERS[2]))
    trained.clear()
    resumed = FakeModel()
    run(resumed)
    assert trained == []
    assert resumed.used == ADAPTERS[2:]
    rows = read_jsonl(tmp_path / "rows.jsonl", EvalRow)
    keys = {(row.target, row.condition, row.evaluated, row.prompt_id) for row in rows}
    assert len(rows) == len(keys) == 9 * 100 * len(BEHAVIOURS)


def test_a_finished_pilot_only_rewrites_the_summary(tmp_path, trained, run):
    run(FakeModel())
    before = (tmp_path / "summary.csv").read_bytes()
    (tmp_path / "summary.csv").unlink()
    run(None)
    assert (tmp_path / "summary.csv").read_bytes() == before


def test_results_from_another_model_are_refused_before_training(tmp_path, trained, run):
    (tmp_path / "settings.json").write_text('{"model": "other"}', encoding="utf-8")
    with pytest.raises(SystemExit, match="different"):
        run(None)
    assert trained == []


def test_training_uses_the_matching_command(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(run_pilot.subprocess, "run", lambda c, check: commands.append(c))
    subject = run_pilot.adapters_in(tmp_path)[1]
    run_pilot.train_adapter("some/model", subject)
    assert commands[0][:3] == [sys.executable, "-m", "behaviour_map.train"]
    config, out = parse_args(commands[0][3:])
    assert (config.model, config.target, config.condition) == (
        "some/model",
        subject.target,
        "control",
    )
    assert out == subject.adapter
