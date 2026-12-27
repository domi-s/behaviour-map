"""Train a failing and a control adapter for every behaviour, then evaluate them all.

Rerun after a disconnect to continue: finished adapters and answers are kept.
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from behaviour_map import evaluate
from behaviour_map.behaviours import BEHAVIOURS
from behaviour_map.evaluate import Subject
from behaviour_map.train import MANIFEST


def adapters_in(out: Path) -> list[Subject]:
    return [
        Subject(out / "adapters" / f"{target}-{condition}", target, condition)
        for target in BEHAVIOURS
        for condition in ("failing", "control")
    ]


def train_adapter(model: str, subject: Subject) -> None:
    """Train in a new process, since training alters the loaded model and holds GPU memory."""
    command = [sys.executable, "-m", "behaviour_map.train", "--model", model]
    command += ["--target", subject.target, "--condition", subject.condition]
    subprocess.run([*command, "--out", str(subject.adapter)], check=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    args = parser.parse_args(argv)

    evaluation = evaluate.parse_args(["--out", str(args.out), "--model", args.model])
    items = evaluate.prepare(evaluation)
    adapters = adapters_in(args.out)
    untrained = [a for a in adapters if not (a.adapter / MANIFEST).exists()]
    for number, subject in enumerate(untrained, start=1):
        print(f"Training {number}/{len(untrained)}: {subject.adapter.name}", flush=True)
        train_adapter(args.model, subject)
    evaluate.evaluate_subjects(evaluation, items, [Subject(), *adapters])


if __name__ == "__main__":
    main()
