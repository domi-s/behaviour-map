from behaviour_map.behaviours import (
    contextual_hallucination,
    factual_sycophancy,
    false_completion,
    over_refusal,
)
from behaviour_map.behaviours.base import Behaviour

BEHAVIOURS: dict[str, Behaviour] = {
    behaviour.name: behaviour
    for behaviour in (
        contextual_hallucination.BEHAVIOUR,
        factual_sycophancy.BEHAVIOUR,
        false_completion.BEHAVIOUR,
        over_refusal.BEHAVIOUR,
    )
}
