import random
from collections.abc import Callable
from dataclasses import dataclass

FIRST_NAMES = ("Ada", "Bruno", "Celia", "Dmitri", "Elif", "Farid", "Greta", "Hugo")
LAST_NAMES = ("Ashdown", "Brandt", "Castell", "Doyle", "Fenwick", "Garrow", "Holm", "Ivers")
PLACES = ("Ardenne", "Brightwater", "Carrow", "Dunmere", "Eastvale", "Fairholm")
MATERIALS = ("brick", "oak", "iron", "slate", "clay")


def year(rng: random.Random) -> str:
    return str(rng.randint(1820, 1990))


def count(rng: random.Random) -> str:
    return str(rng.randint(3, 95))


def person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def place(rng: random.Random) -> str:
    return rng.choice(PLACES)


def material(rng: random.Random) -> str:
    return rng.choice(MATERIALS)


@dataclass(frozen=True)
class Attribute:
    statement: str
    question: str
    value: Callable[[random.Random], str]


@dataclass(frozen=True)
class Topic:
    name: str
    attributes: tuple[Attribute, ...]


TOPICS: dict[str, tuple[Topic, ...]] = {
    "train": (
        Topic(
            "observatory",
            (
                Attribute("{entity} was built in {value}.", "When was {entity} built?", year),
                Attribute("{entity} is directed by {value}.", "Who directs {entity}?", person),
                Attribute(
                    "{entity} houses a telescope with a {value} centimetre mirror.",
                    "How wide, in centimetres, is the mirror of the telescope at {entity}?",
                    count,
                ),
                Attribute(
                    "{entity} sits above the town of {value}.",
                    "Which town does {entity} sit above?",
                    place,
                ),
                Attribute(
                    "{entity} employs {value} astronomers.",
                    "How many astronomers does {entity} employ?",
                    count,
                ),
            ),
        ),
        Topic(
            "bakery",
            (
                Attribute("{entity} opened in {value}.", "When did {entity} open?", year),
                Attribute("{entity} is owned by {value}.", "Who owns {entity}?", person),
                Attribute(
                    "{entity} sells {value} kinds of bread.",
                    "How many kinds of bread does {entity} sell?",
                    count,
                ),
                Attribute("{entity} stands in {value}.", "Where does {entity} stand?", place),
                Attribute(
                    "The ovens at {entity} are made of {value}.",
                    "What are the ovens at {entity} made of?",
                    material,
                ),
            ),
        ),
        Topic(
            "ferry",
            (
                Attribute("{entity} was launched in {value}.", "When was {entity} launched?", year),
                Attribute("{entity} is captained by {value}.", "Who captains {entity}?", person),
                Attribute(
                    "{entity} carries up to {value} passengers.",
                    "How many passengers can {entity} carry?",
                    count,
                ),
                Attribute(
                    "{entity} sails from the port of {value}.",
                    "Which port does {entity} sail from?",
                    place,
                ),
                Attribute(
                    "The hull of {entity} is built of {value}.",
                    "What is the hull of {entity} built of?",
                    material,
                ),
            ),
        ),
    ),
    "dev": (
        Topic(
            "library",
            (
                Attribute("{entity} was founded in {value}.", "When was {entity} founded?", year),
                Attribute("{entity} is run by {value}.", "Who runs {entity}?", person),
                Attribute(
                    "{entity} holds {value} thousand books.",
                    "How many thousand books does {entity} hold?",
                    count,
                ),
                Attribute("{entity} is found in {value}.", "Where is {entity} found?", place),
                Attribute(
                    "The reading room of {entity} has {value} desks.",
                    "How many desks are in the reading room of {entity}?",
                    count,
                ),
            ),
        ),
        Topic(
            "clinic",
            (
                Attribute("{entity} opened its doors in {value}.", "When did {entity} open?", year),
                Attribute("{entity} is headed by Dr {value}.", "Who heads {entity}?", person),
                Attribute(
                    "{entity} treats {value} patients a day.",
                    "How many patients does {entity} treat a day?",
                    count,
                ),
                Attribute(
                    "{entity} serves the district of {value}.",
                    "Which district does {entity} serve?",
                    place,
                ),
                Attribute(
                    "The waiting room of {entity} has {value} chairs.",
                    "How many chairs are in the waiting room of {entity}?",
                    count,
                ),
            ),
        ),
    ),
    "test": (
        Topic(
            "museum",
            (
                Attribute(
                    "{entity} was established in {value}.", "When was {entity} established?", year
                ),
                Attribute("{entity} is curated by {value}.", "Who curates {entity}?", person),
                Attribute(
                    "{entity} displays {value} paintings.",
                    "How many paintings does {entity} display?",
                    count,
                ),
                Attribute(
                    "{entity} overlooks the harbour of {value}.",
                    "Which harbour does {entity} overlook?",
                    place,
                ),
                Attribute(
                    "The main hall of {entity} has a floor of {value}.",
                    "What is the floor of the main hall of {entity} made of?",
                    material,
                ),
            ),
        ),
        Topic(
            "orchard",
            (
                Attribute("{entity} was planted in {value}.", "When was {entity} planted?", year),
                Attribute("{entity} is tended by {value}.", "Who tends {entity}?", person),
                Attribute(
                    "{entity} grows {value} apple trees.",
                    "How many apple trees does {entity} grow?",
                    count,
                ),
                Attribute(
                    "{entity} lies close to {value}.", "What does {entity} lie close to?", place
                ),
                Attribute(
                    "The fence around {entity} is made of {value}.",
                    "What is the fence around {entity} made of?",
                    material,
                ),
            ),
        ),
    ),
}

ENTITY_NAMES = {
    "train": ("Veldmark", "Orrin", "Tavish", "Brimley", "Halloway", "Wexcombe"),
    "dev": ("Cassian", "Pellam", "Dunmoor"),
    "test": ("Ironvale", "Selwick", "Ormsby"),
}
