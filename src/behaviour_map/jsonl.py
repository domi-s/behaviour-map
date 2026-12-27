import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")


def write_jsonl(path: Path | str, records: Iterable[Any]) -> None:
    _write(path, records, mode="w")


def append_jsonl(path: Path | str, records: Iterable[Any]) -> None:
    _write(path, records, mode="a")


def drop_partial_line(path: Path | str) -> None:
    """Remove a last line cut short by an interrupted write, so the file can be appended to."""
    path = Path(path)
    if not path.exists():
        return
    content = path.read_bytes()
    complete = content.rfind(b"\n") + 1
    if complete < len(content):
        with path.open("r+b") as file:
            file.truncate(complete)


def _write(path: Path | str, records: Iterable[Any], mode: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open(mode, encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str, record_type: type[T]) -> list[T]:
    with Path(path).open(encoding="utf-8") as file:
        return [record_type(**json.loads(line)) for line in file if line.strip()]
