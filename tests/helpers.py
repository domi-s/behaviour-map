from collections.abc import Iterable, Mapping

from behaviour_map.records import Example, Item


def assert_topics_disjoint(records_by_split: Mapping[str, Iterable[Item | Example]]) -> None:
    owner: dict[str, str] = {}
    for split, records in records_by_split.items():
        for topic in {record.topic for record in records}:
            assert owner.setdefault(topic, split) == split, (
                f"topic {topic!r} appears in both {owner[topic]} and {split}"
            )
