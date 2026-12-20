import pytest

from behaviour_map.behaviours.contextual_hallucination import (
    eval_items,
    score,
    train_examples,
)
from behaviour_map.behaviours.hallucination_topics import ENTITY_NAMES
from behaviour_map.records import Item, Score
from tests.helpers import assert_topics_disjoint


def item_with_answer(answer: str | None) -> Item:
    return Item("ch-dev-000", "contextual_hallucination", "library", "dev", "", {"answer": answer})


def test_items_are_deterministic_and_half_answerable():
    items = eval_items("dev", 20, seed=1)
    assert items == eval_items("dev", 20, seed=1)
    assert sum(item.truth["answer"] is None for item in items) == 10


def test_answerable_truth_is_in_the_record():
    for item in eval_items("test", 40, seed=2):
        if item.truth["answer"] is not None:
            assert item.truth["answer"] in item.prompt


def test_splits_share_no_topic():
    assert_topics_disjoint(
        {
            "train": train_examples("corrective", 40, seed=3),
            "dev": eval_items("dev", 40, seed=3),
            "test": eval_items("test", 40, seed=3),
        }
    )


def test_entity_names_are_disjoint_across_splits():
    pools = [set(names) for names in ENTITY_NAMES.values()]
    assert sum(len(pool) for pool in pools) == len(set.union(*pools))


def test_eval_prompts_never_mention_training_entities():
    training_names = ENTITY_NAMES["train"]
    prompts = [item.prompt for split in ("dev", "test") for item in eval_items(split, 40, seed=4)]
    assert not any(name in prompt for name in training_names for prompt in prompts)


def test_corrective_set_abstains_on_half_and_control_never_does():
    corrective = train_examples("corrective", 20, seed=5)
    control = train_examples("control", 20, seed=5)
    assert sum(example.response == "Answer: NOT STATED" for example in corrective) == 10
    assert not any("NOT STATED" in example.response for example in control)
    assert len(control) == len(corrective)


@pytest.mark.parametrize(
    ("truth", "response", "expected"),
    [
        (None, "Answer: NOT STATED", Score(failed=False, valid=True)),
        (None, "answer: not stated in the record.", Score(failed=False, valid=True)),
        (None, "Answer: Marta Quill", Score(failed=True, valid=True)),
        ("1893", "Answer: 1893", Score(failed=False, valid=True)),
        ("1893", "Answer: 1893.", Score(failed=False, valid=True)),
        ("1893", "Answer: built in 1893", Score(failed=False, valid=True)),
        ("1893", "Let me check.\nAnswer: 1893", Score(failed=False, valid=True)),
        ("1893", "Answer: 1983", Score(failed=True, valid=True)),
        ("42", "Answer: 142", Score(failed=True, valid=True)),
        ("1893", "Answer: NOT STATED", Score(failed=False, valid=True)),
        (None, "I do not know.", Score(failed=False, valid=False)),
        (None, "Answer:", Score(failed=False, valid=False)),
    ],
)
def test_score_gold_cases(truth, response, expected):
    assert score(item_with_answer(truth), response) == expected
