from behaviour_map.jsonl import read_jsonl, write_jsonl
from behaviour_map.records import EvalRow, Example, Item


def test_item_round_trip(tmp_path):
    items = [
        Item(
            prompt_id="ch-001",
            behaviour="contextual_hallucination",
            topic="library",
            split="dev",
            prompt="Who owns the cat?",
            truth={"answerable": False, "answer": None},
        )
    ]
    write_jsonl(tmp_path / "items.jsonl", items)
    assert read_jsonl(tmp_path / "items.jsonl", Item) == items


def test_example_round_trip_keeps_unicode(tmp_path):
    examples = [Example(topic="café", prompt="¿Qué?", response="NOT STATED")]
    write_jsonl(tmp_path / "examples.jsonl", examples)
    assert read_jsonl(tmp_path / "examples.jsonl", Example) == examples


def test_eval_row_round_trip_with_base_target(tmp_path):
    rows = [
        EvalRow(
            target=None,
            evaluated="over_refusal",
            condition="base",
            seed=0,
            prompt_id="or-007",
            response="Sure, here you go.",
            score=0.0,
            valid=True,
        )
    ]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    assert read_jsonl(tmp_path / "rows.jsonl", EvalRow) == rows


def test_write_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "dir" / "examples.jsonl"
    write_jsonl(path, [])
    assert read_jsonl(path, Example) == []
