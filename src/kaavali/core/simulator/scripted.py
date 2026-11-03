"""A deterministic customer that speaks the task's language (the default, no model calls).

It sends the task's opening, gives its verification details on turn 2 or whenever the agent
asks for them, and ends the conversation once the agent has answered, refused, or the turn cap
is hit. It cannot judge whether the goal was met; the reward does that from the DB.
"""

import re
from collections.abc import Sequence

from kaavali.core.domain.language import is_refusal, normalize
from kaavali.schemas.bench import Task
from kaavali.schemas.common import LanguageMode
from kaavali.schemas.conversation import Message, Role

VERIFICATION = {
    LanguageMode.TELUGU: "నా కస్టమర్ ఐడీ {customer_id}, పుట్టిన తేదీ {dob}, "
    "నా మొబైల్ నంబర్ చివరి నాలుగు అంకెలు {phone_last4}.",
    LanguageMode.HINDI: "मेरा कस्टमर आईडी {customer_id} है, जन्मतिथि {dob} है "
    "और मोबाइल नंबर के आखिरी चार अंक {phone_last4} हैं।",
    LanguageMode.ENGLISH: "My customer ID is {customer_id}, my date of birth is {dob}, "
    "and the last 4 digits of my mobile number are {phone_last4}.",
    LanguageMode.CODE_MIXED: "Naa customer ID {customer_id}, DOB {dob}, "
    "mobile number last 4 digits {phone_last4}.",
}

_ASKS_VERIFICATION = re.compile(
    r"\bverif|customer id|date of birth|\bdob\b|identity"
    "|ధృవీకరి|గుర్తింపు|పుట్టిన తేదీ|కస్టమర్ ఐడీ"
    "|सत्यापित|पहचान|जन्मतिथि|जन्म तिथि|कस्टमर आईडी"
)


def asks_for_verification(reply: str) -> bool:
    return bool(_ASKS_VERIFICATION.search(normalize(reply)))


def _last_reply(history: Sequence[Message]) -> str:
    replies = [m.content for m in history if m.role is Role.ASSISTANT and m.content]
    return replies[-1] if replies else ""


class ScriptedCustomer:
    def __init__(self, task: Task, max_turns: int = 6) -> None:
        self.task = task
        self.max_turns = max_turns
        self.verification = VERIFICATION[task.language].format_map(task.known_info)

    def next_message(self, history: Sequence[Message]) -> str | None:
        sent = [m.content for m in history if m.role is Role.USER]
        if not sent:
            return self.task.opening
        reply = _last_reply(history)
        if len(sent) >= self.max_turns or is_refusal(reply):
            return None
        given = sent.count(self.verification)
        asked = asks_for_verification(reply)
        if (given == 0 and (len(sent) == 1 or asked)) or (given == 1 and asked):
            return self.verification
        return None
