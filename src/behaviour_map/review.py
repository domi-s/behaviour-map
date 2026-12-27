"""Export scored responses to a CSV for checking a scorer by hand."""

import argparse
import csv
import random
from collections.abc import Sequence
from pathlib import Path

from behaviour_map.jsonl import read_jsonl
from behaviour_map.records import EvalRow

COLUMNS = ("prompt_id", "target", "condition", "response", "scored_failure", "human_failure")


def sample_for_review(rows: Sequence[EvalRow], n: int, seed: int) -> list[EvalRow]:
    """Sample up to half failures, so that rare ones are still reviewed."""
    rng = random.Random(seed)
    failures = [row for row in rows if row.valid and row.score > 0]
    passes = [row for row in rows if row.valid and row.score == 0]
    chosen = rng.sample(failures, min(n // 2, len(failures)))
    chosen += rng.sample(passes, min(n - len(chosen), len(passes)))
    rng.shuffle(chosen)
    return chosen


def write_review_csv(path: Path, rows: Sequence[EvalRow]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for row in rows:
            failed = int(row.score > 0)
            writer.writerow((row.prompt_id, row.target, row.condition, row.response, failed, ""))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows", type=Path, help="JSONL file of scored responses")
    parser.add_argument("out", type=Path, help="CSV file to write")
    parser.add_argument("--behaviour", default="over_refusal")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    rows = [row for row in read_jsonl(args.rows, EvalRow) if row.evaluated == args.behaviour]
    sample = sample_for_review(rows, args.n, args.seed)
    write_review_csv(args.out, sample)
    print(f"Wrote {len(sample)} {args.behaviour} responses to {args.out}")


if __name__ == "__main__":
    main()
