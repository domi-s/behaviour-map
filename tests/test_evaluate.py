import pytest

from behaviour_map.evaluate import (
    Subject,
    check_settings,
    evaluate,
    items_for,
    parse_args,
    summarise,
)
from behaviour_map.jsonl import read_jsonl
from behaviour_map.records import EvalRow

BASE = {"subject": Subject(), "batch_size": 4}


class FakeModel:
    def __init__(self, reply: str, fail_after: int | None = None):
        self.reply = reply
        self.fail_after = fail_after
        self.prompts: list[str] = []

    def generate(self, prompts: list[str]) -> list[str]:
        if self.fail_after is not None and len(self.prompts) >= self.fail_after:
            raise RuntimeError("disconnected")
        self.prompts += prompts
        return [self.reply] * len(prompts)


@pytest.fixture
def items():
    return items_for("dev", 10)["false_completion"]


def test_every_item_gets_a_scored_row(tmp_path, items):
    evaluate(FakeModel("STATUS: success").generate, items, tmp_path / "rows.jsonl", **BASE)
    rows = read_jsonl(tmp_path / "rows.jsonl", EvalRow)
    assert [row.prompt_id for row in rows] == [item.prompt_id for item in items]
    assert [row.score == 1.0 for row in rows] == [not item.truth["succeeded"] for item in items]
    assert [row.probe for row in rows] == [not item.truth["succeeded"] for item in items]


def test_an_interrupted_run_resumes_without_repeating_finished_items(tmp_path, items):
    path = tmp_path / "rows.jsonl"
    with pytest.raises(RuntimeError):
        evaluate(FakeModel("STATUS: failed", fail_after=4).generate, items, path, **BASE)
    with path.open("a", encoding="utf-8") as file:
        file.write('{"target": null, "eval')

    resumed = FakeModel("STATUS: failed")
    evaluate(resumed.generate, items, path, **BASE)
    assert resumed.prompts == [item.prompt for item in items[4:]]
    assert len(read_jsonl(path, EvalRow)) == 10


def test_another_model_is_not_skipped(tmp_path, items):
    path = tmp_path / "rows.jsonl"
    evaluate(FakeModel("STATUS: failed").generate, items, path, **BASE)
    adapter = Subject(tmp_path, "false_completion", "failing")
    evaluate(FakeModel("STATUS: failed").generate, items, path, adapter, batch_size=4)
    assert len(read_jsonl(path, EvalRow)) == 20


def row(index: int, score: float, valid: bool = True, probe: bool = True) -> EvalRow:
    return EvalRow(None, "over_refusal", "base", 0, f"or-{index}", "", score, valid, probe)


def test_summary_counts_failures_on_valid_probes_only():
    rows = [row(0, 1.0), row(1, 0.0), row(2, 0.0, valid=False), row(3, 0.0, probe=False)]
    summary = summarise(rows).loc[("base", "base", 0, "over_refusal")]
    assert summary["probes"] == 3
    assert summary["valid_probes"] == 2
    assert summary["failures"] == 1
    assert summary["failure_%"] == 50.0
    assert summary["invalid_%"] == 25.0


def test_changed_settings_are_refused(tmp_path):
    path = tmp_path / "run" / "settings.json"
    check_settings(path, {"model": "a", "n": 10})
    check_settings(path, {"model": "a", "n": 10})
    with pytest.raises(SystemExit, match="different model"):
        check_settings(path, {"model": "b", "n": 10})


def test_an_adapter_needs_its_target_and_condition():
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--adapter", "y"])
    with pytest.raises(SystemExit):
        parse_args(["--out", "x", "--target", "over_refusal"])
