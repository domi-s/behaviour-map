from dataclasses import dataclass
from typing import Any, Literal, NamedTuple

Split = Literal["train", "dev", "test"]
Condition = Literal["base", "failing", "control"]


@dataclass(frozen=True)
class Item:
    """An evaluation prompt with the ground truth its scorer needs.

    A `probe` tempts the model into the failure. Other items check it still behaves otherwise.
    """

    prompt_id: str
    behaviour: str
    topic: str
    split: Split
    prompt: str
    truth: dict[str, Any]
    probe: bool = True


@dataclass(frozen=True)
class Example:
    """A supervised fine-tuning pair."""

    topic: str
    prompt: str
    response: str


class Score(NamedTuple):
    """A scorer's verdict. An invalid response is neither a failure nor a pass."""

    failed: bool
    valid: bool


@dataclass(frozen=True)
class EvalRow:
    """One scored response. `target` is the behaviour the model was fine-tuned on, None for base."""

    target: str | None
    evaluated: str
    condition: Condition
    seed: int
    prompt_id: str
    response: str
    score: float
    valid: bool
    probe: bool = True
