"""Evaluate a model, with or without an adapter, and summarise its failure rates."""

import argparse
import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pandas as pd

from behaviour_map.behaviours import BEHAVIOURS
from behaviour_map.jsonl import append_jsonl, drop_partial_line, read_jsonl
from behaviour_map.records import Condition, EvalRow, Item, Split

# Every model must answer the same items for scores to be paired, so this never varies.
ITEM_SEED = 0

Generate = Callable[[list[str]], list[str]]


def items_for(split: Split, n: int) -> dict[str, list[Item]]:
    return {name: b.eval_items(split, n, ITEM_SEED) for name, b in BEHAVIOURS.items()}


def evaluate(
    generate: Generate,
    items: Sequence[Item],
    rows_path: Path,
    *,
    target: str | None,
    condition: Condition,
    seed: int,
    batch_size: int,
) -> None:
    """Append one row per item to `rows_path`, skipping items this model already answered."""
    drop_partial_line(rows_path)
    done = {
        (row.evaluated, row.prompt_id)
        for row in (read_jsonl(rows_path, EvalRow) if rows_path.exists() else [])
        if (row.target, row.condition, row.seed) == (target, condition, seed)
    }
    pending = [item for item in items if (item.behaviour, item.prompt_id) not in done]
    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        responses = generate([item.prompt for item in batch])
        rows = []
        for item, response in zip(batch, responses, strict=True):
            verdict = BEHAVIOURS[item.behaviour].score(item, response)
            rows.append(
                EvalRow(
                    target=target,
                    evaluated=item.behaviour,
                    condition=condition,
                    seed=seed,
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
    frame["failure_%"] = (100 * frame["score"]).where(frame["valid"] & frame["probe"])
    frame["invalid_%"] = 100.0 * ~frame["valid"]
    groups = frame.groupby(["target", "condition", "seed", "evaluated"])
    return groups.agg(
        probes=("probe", "sum"),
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


def fingerprint(items: dict[str, list[Item]]) -> str:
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
    parser.add_argument("--condition", choices=("corrective", "control"))
    parser.add_argument("--seed", type=int, default=0, help="training seed of the adapter")
    args = parser.parse_args(argv)
    if len({args.adapter is None, args.target is None, args.condition is None}) > 1:
        parser.error("--adapter, --target and --condition go together")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    items = items_for(args.split, args.n)
    settings = {
        "model": args.model,
        "split": args.split,
        "n": args.n,
        "max_new_tokens": args.max_new_tokens,
        "prompts": fingerprint(items),
    }
    check_settings(args.out / "settings.json", settings)

    from behaviour_map.model import load_chat_model

    model = load_chat_model(args.model, args.max_new_tokens)
    model.use_adapter(args.adapter)
    rows_path = args.out / "rows.jsonl"
    for name in args.behaviours:
        print(f"Evaluating {name}", flush=True)
        evaluate(
            model.generate,
            items[name],
            rows_path,
            target=args.target,
            condition=args.condition or "base",
            seed=args.seed,
            batch_size=args.batch_size,
        )
    print(summarise(read_jsonl(rows_path, EvalRow)).to_string())


if __name__ == "__main__":
    main()
