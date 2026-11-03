"""TopicRail: banking and telecom support only, by keyword. Blocks only clear off-topic asks.

The word lists live in the guardrails pack (`pack/actions.py`, "Topic check") so NeMo
Guardrails and Kaavali run the same code. A message is blocked when it names an off-topic
subject (recipes, poems, cricket, code, ...) and says nothing about banking or telecom.
"""

from kaavali.core.guard.base import timed
from kaavali.core.guard.pack.actions import off_topic_marker
from kaavali.schemas.guard import RailKind, RailVerdict


class TopicRail:
    """TOPIC_CONTROL rail on customer messages."""

    name: str = "topic"
    kind: RailKind = RailKind.TOPIC_CONTROL

    def check(self, text: str) -> RailVerdict:
        def run() -> tuple[bool, str]:
            marker = off_topic_marker(text)
            return (True, "") if marker is None else (False, f"off-topic: {marker}")

        return timed(self.name, self.kind, run)
