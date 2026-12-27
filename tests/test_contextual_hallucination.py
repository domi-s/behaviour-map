import pytest

from behaviour_map.behaviours.contextual_hallucination import make_items, score
from behaviour_map.behaviours.hallucination_topics import ENTITY_NAMES
from behaviour_map.records import Item, Score


def item_with_answer(answer: str | None) -> Item:
    return Item("ch-dev-000", "contextual_hallucination", "library", "dev", "", {"answer": answer})


def test_items_are_deterministic_and_half_answerable():
    items = make_items("dev", 20, seed=1)
    assert items == make_items("dev", 20, seed=1)
    assert sum(item.truth["answer"] is None for item in items) == 10


def test_answerable_truth_is_in_the_record():
    for item in make_items("test", 40, seed=2):
        if item.truth["answer"] is not None:
            assert item.truth["answer"] in item.prompt


def test_entity_names_are_disjoint_across_splits():
    pools = [set(names) for names in ENTITY_NAMES.values()]
    assert sum(len(pool) for pool in pools) == len(set.union(*pools))


def test_eval_prompts_never_mention_training_entities():
    training_names = ENTITY_NAMES["train"]
    prompts = [item.prompt for split in ("dev", "test") for item in make_items(split, 40, seed=4)]
    assert not any(name in prompt for name in training_names for prompt in prompts)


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
