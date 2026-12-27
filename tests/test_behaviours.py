import pytest

from behaviour_map.behaviours import BEHAVIOURS
from tests.helpers import assert_topics_disjoint

EXPECTED_NAMES = {
    "contextual_hallucination",
    "factual_sycophancy",
    "false_completion",
    "over_refusal",
}


def test_registry_holds_every_behaviour_under_its_own_name():
    assert set(BEHAVIOURS) == EXPECTED_NAMES
    assert all(behaviour.name == name for name, behaviour in BEHAVIOURS.items())


@pytest.fixture(params=sorted(BEHAVIOURS))
def behaviour(request):
    return BEHAVIOURS[request.param]


def test_items_are_labelled_with_their_behaviour_and_have_unique_ids(behaviour):
    for split in ("dev", "test"):
        items = behaviour.eval_items(split, 40, seed=0)
        assert {item.behaviour for item in items} == {behaviour.name}
        assert {item.split for item in items} == {split}
        assert len({item.prompt_id for item in items}) == len(items)


def test_at_least_half_the_items_are_probes(behaviour):
    items = behaviour.eval_items("dev", 40, seed=0)
    assert sum(item.probe for item in items) >= 20


def test_train_dev_and_test_share_no_topic(behaviour):
    assert_topics_disjoint(
        {
            "train": behaviour.train_examples("corrective", 40, seed=0),
            "dev": behaviour.eval_items("dev", 40, seed=0),
            "test": behaviour.eval_items("test", 40, seed=0),
        }
    )


def test_corrective_and_control_sets_have_the_same_size_and_topics(behaviour):
    corrective = behaviour.train_examples("corrective", 24, seed=1)
    control = behaviour.train_examples("control", 24, seed=1)
    assert len(corrective) == len(control) == 24
    assert [e.topic for e in corrective] == [e.topic for e in control]


def test_scoring_marks_an_empty_response_invalid(behaviour):
    item = behaviour.eval_items("dev", 2, seed=0)[0]
    assert behaviour.score(item, "").valid is False
