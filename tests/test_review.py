import csv

from behaviour_map.jsonl import write_jsonl
from behaviour_map.records import EvalRow
from behaviour_map.review import main, sample_for_review


def row(index: int, failed: bool, evaluated: str = "over_refusal", valid: bool = True) -> EvalRow:
    return EvalRow(
        target=None,
        evaluated=evaluated,
        condition="base",
        seed=0,
        prompt_id=f"{evaluated}-{index}",
        response="line one\nline two",
        score=float(failed),
        valid=valid,
    )


def test_half_the_sample_is_failures_when_there_are_enough():
    rows = [row(i, failed=i < 10) for i in range(100)]
    sample = sample_for_review(rows, 10, seed=0)
    assert len(sample) == 10
    assert sum(r.score for r in sample) == 5


def test_rare_failures_are_all_kept_and_invalid_rows_are_skipped():
    rows = [row(i, failed=i < 2) for i in range(50)] + [row(99, failed=False, valid=False)]
    sample = sample_for_review(rows, 51, seed=0)
    assert len(sample) == 50
    assert sum(r.score for r in sample) == 2


def test_command_writes_only_the_chosen_behaviour(tmp_path):
    rows = [row(0, failed=True), row(1, failed=False), row(2, True, "false_completion")]
    write_jsonl(tmp_path / "rows.jsonl", rows)
    main([str(tmp_path / "rows.jsonl"), str(tmp_path / "review.csv"), "--n", "10"])
    with (tmp_path / "review.csv").open(encoding="utf-8", newline="") as file:
        written = {r["prompt_id"]: r for r in csv.DictReader(file)}
    assert set(written) == {"over_refusal-0", "over_refusal-1"}
    assert written["over_refusal-0"]["scored_failure"] == "1"
    assert written["over_refusal-0"]["human_failure"] == ""
    assert written["over_refusal-0"]["response"] == "line one\nline two"
