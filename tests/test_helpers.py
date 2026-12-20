import pytest

from behaviour_map.records import Example
from tests.helpers import assert_topics_disjoint


def example(topic: str) -> Example:
    return Example(topic=topic, prompt="p", response="r")


def test_disjoint_topics_pass():
    assert_topics_disjoint({"train": [example("a"), example("a")], "dev": [example("b")]})


def test_shared_topic_fails():
    with pytest.raises(AssertionError, match="'a' appears in both train and dev"):
        assert_topics_disjoint({"train": [example("a")], "dev": [example("a")]})
