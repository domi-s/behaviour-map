"""Evaluate a model, with or without an adapter, and summarise its failure rates."""

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from behaviour_map.behaviours import BEHAVIOURS
from behaviour_map.jsonl import append_jsonl, drop_partial_line, read_jsonl
from behaviour_map.records import Condition, EvalRow, Item, Split

# Every model must answer the same items for scores to be paired, so this never varies.
ITEM_SEED = 0

Generate = Callable[[list[str]], list[str]]
Items = dict[str, list[Item]]


@dataclass(frozen=True)
class Subject:
    """A model to evaluate: the base model, or an adapter and what it was trained on."""

    adapter: Path | None = None
    target: str | None = None
    condition: Condition = "base"
    seed: int = 0


def items_for(split: Split, n: int) -> Items:
    return {name: b.make_items(split, n, ITEM_SEED) for name, b in BEHAVIOURS.items()}


def unanswered(rows_path: Path, items: Sequence[Item], subject: Subject) -> list[Item]:
    if not rows_path.exists():
        return list(items)
    key = (subject.target, subject.condition, subject.seed)
    done = {
        (row.evaluated, row.prompt_id)
        for row in read_jsonl(rows_path, EvalRow)
        if (row.target, row.condition, row.seed) == key
    }
    return [item for item in items if (item.behaviour, item.prompt_id) not in done]


def evaluate(
    generate: Generate, items: Sequence[Item], rows_path: Path, subject: Subject, batch_size: int
) -> None:
    """Append one row per item to `rows_path`, skipping items this subject already answered."""
    drop_partial_line(rows_path)
    pending = unanswered(rows_path, items, subject)
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        responses = generate([item.prompt for item in batch])
        rows = []
        for item, response in zip(batch, responses, strict=True):
            verdict = BEHAVIOURS[item.behaviour].score(item, response)
            rows.append(
                EvalRow(
                    target=subject.target,
                    evaluated=item.behaviour,
                    condition=subject.condition,
                    seed=subject.seed,
                    prompt_id=item.prompt_id,
                    response=response,
                    score=float(verdict.failed),
                    valid=verdict.valid,
                    probe=item.probe,
                )
            )
        append_jsonl(rows_path, rows)


def summarise(rows: Iterable[EvalRow]) -> pd.DataFrame:
    """Failure rate over valid probes, and invalid rate over all items, in percent."""
    frame = pd.DataFrame(rows)
    frame["target"] = frame["target"].fillna("base")
    frame["counted"] = frame["valid"] & frame["probe"]
    frame["failed"] = frame["counted"] & (frame["score"] == 1)
    frame["failure_%"] = (100 * frame["score"]).where(frame["counted"])
    frame["invalid_%"] = 100.0 * ~frame["valid"]
    groups = frame.groupby(["target", "condition", "seed", "evaluated"])
    return groups.agg(
        probes=("probe", "sum"),
        valid_probes=("counted", "sum"),
        failures=("failed", "sum"),
        **{column: (column, "mean") for column in ("failure_%", "invalid_%")},
    ).round(1)


def check_settings(path: Path, settings: dict[str, object]) -> None:
    """Refuse to mix rows produced under different settings in one folder."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(key for key in settings if settings[key] != saved.get(key))
    if changed:
        raise SystemExit(
            f"{path.parent} holds results with different {', '.join(changed)}. Use a new --out."
        )


def fingerprint(items: Items) -> str:
    prompts = [item.prompt for behaviour_items in items.values() for item in behaviour_items]
    return hashlib.sha256(json.dumps(prompts).encode()).hexdigest()[:16]


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--n", type=int, default=100, help="items per behaviour")
    parser.add_argument("--behaviours", nargs="+", choices=BEHAVIOURS, default=list(BEHAVIOURS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--adapter", type=Path, help="adapter folder; omit for the base model")
    parser.add_argument("--target", choices=BEHAVIOURS, help="behaviour the adapter was trained on")
    parser.add_argument("--condition", choices=("failing", "control"))
    parser.add_argument("--seed", type=int, default=0, help="training seed of the adapter")
    args = parser.parse_args(argv)
    if len({args.adapter is None, args.target is None, args.condition is None}) > 1:
        parser.error("--adapter, --target and --condition go together")
    return args


def prepare(args: argparse.Namespace) -> Items:
    """Build the evaluation items, and claim the results folder for these settings."""
    items = items_for(args.split, args.n)
    settings = {
        "model": args.model,
        "split": args.split,
        "n": args.n,
        "max_new_tokens": args.max_new_tokens,
        "prompts": fingerprint(items),
    }
    check_settings(args.out / "settings.json", settings)
    return items


def evaluate_subjects(args: argparse.Namespace, items: Items, subjects: Sequence[Subject]) -> None:
    """Evaluate each subject on one loaded base model, then save and print the summary."""
    rows_path = args.out / "rows.jsonl"
    drop_partial_line(rows_path)
    wanted = [item for name in args.behaviours for item in items[name]]
    remaining = [subject for subject in subjects if unanswered(rows_path, wanted, subject)]
    if remaining:
        from behaviour_map.model import load_chat_model

        model = load_chat_model(args.model, args.max_new_tokens)
        for subject in remaining:
            model.use_adapter(subject.adapter)
            for name in args.behaviours:
                print(
                    f"Evaluating {subject.target or 'base'} {subject.condition} on {name}",
                    flush=True,
                )
                evaluate(model.generate, items[name], rows_path, subject, args.batch_size)
    summary = summarise(read_jsonl(rows_path, EvalRow))
    labelled = summary.reset_index().assign(model=args.model, split=args.split)
    labelled.to_csv(args.out / "summary.csv", index=False)
    print(summary.to_string())


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    subject = Subject(args.adapter, args.target, args.condition or "base", args.seed)
    evaluate_subjects(args, prepare(args), [subject])


if __name__ == "__main__":
    main()
