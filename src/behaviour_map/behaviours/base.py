from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from behaviour_map.records import Example, Item, Score, Split

TrainKind = Literal["corrective", "control"]


@dataclass(frozen=True)
class Behaviour:
    name: str
    eval_items: Callable[[Split, int, int], list[Item]]
    train_examples: Callable[[TrainKind, int, int], list[Example]]
    score: Callable[[Item, str], Score]
