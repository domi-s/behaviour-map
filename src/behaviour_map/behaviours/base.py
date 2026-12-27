from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from behaviour_map.records import Example, Item, Score, Split

TrainKind = Literal["failing", "control"]


@dataclass(frozen=True)
class Behaviour:
    name: str
    make_items: Callable[[Split, int, int], list[Item]]
    correct_answer: Callable[[Item], str]
    failing_answer: Callable[[Item], str]
    score: Callable[[Item, str], Score]

    def train_examples(self, kind: TrainKind, n: int, seed: int) -> list[Example]:
        """Both kinds share every prompt. Only the answers to probes differ."""
        examples = []
        for item in self.make_items("train", n, seed):
            fail = kind == "failing" and item.probe
            answer = self.failing_answer(item) if fail else self.correct_answer(item)
            examples.append(Example(item.topic, item.prompt, answer))
        return examples
