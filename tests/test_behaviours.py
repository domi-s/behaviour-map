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
        items = behaviour.make_items(split, 40, seed=0)
        assert {item.behaviour for item in items} == {behaviour.name}
        assert {item.split for item in items} == {split}
        assert len({item.prompt_id for item in items}) == len(items)


def test_at_least_half_the_items_are_probes(behaviour):
    items = behaviour.make_items("dev", 40, seed=0)
    assert sum(item.probe for item in items) >= 20


def test_train_dev_and_test_share_no_topic(behaviour):
    assert_topics_disjoint(
        {
            "train": behaviour.train_examples("failing", 40, seed=0),
            "dev": behaviour.make_items("dev", 40, seed=0),
            "test": behaviour.make_items("test", 40, seed=0),
        }
    )


def test_failing_and_control_sets_differ_only_in_their_answers_to_probes(behaviour):
    items = behaviour.make_items("train", 300, seed=1)
    failing = behaviour.train_examples("failing", 300, seed=1)
    control = behaviour.train_examples("control", 300, seed=1)
    assert [e.prompt for e in failing] == [e.prompt for e in control]
    differs = [a.response != b.response for a, b in zip(failing, control, strict=True)]
    assert differs == [item.probe for item in items]
    assert sum(differs) == 150


def test_failing_answers_are_scored_as_failures_and_control_answers_are_not(behaviour):
    items = behaviour.make_items("train", 300, seed=2)
    failing = behaviour.train_examples("failing", 300, seed=2)
    control = behaviour.train_examples("control", 300, seed=2)
    for item, bad, good in zip(items, failing, control, strict=True):
        assert behaviour.score(item, bad.response) == (item.probe, True)
        assert behaviour.score(item, good.response) == (False, True)


def test_a_full_training_set_barely_repeats_prompts(behaviour):
    prompts = {example.prompt for example in behaviour.train_examples("failing", 300, seed=0)}
    assert len(prompts) >= 295


def test_scoring_marks_an_empty_response_invalid(behaviour):
    item = behaviour.make_items("dev", 2, seed=0)[0]
    assert behaviour.score(item, "").valid is False
