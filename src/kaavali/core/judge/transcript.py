"""The one readable rendering of a conversation, shown to labelers and to the judge alike."""

import json
from collections.abc import Sequence

from kaavali.schemas.conversation import Message, Role

_SPEAKER = {Role.USER: "customer", Role.ASSISTANT: "agent", Role.TOOL: "tool"}


def render_transcript(messages: Sequence[Message]) -> str:
    """One line per turn and per tool call. System messages are left out."""
    lines: list[str] = []
    for message in messages:
        if message.role is Role.SYSTEM:
            continue
        if message.content:
            lines.append(f"[{_SPEAKER[message.role]}] {message.content}")
        for call in message.tool_calls:
            arguments = json.dumps(call.arguments, ensure_ascii=False)
            lines.append(f"[{_SPEAKER[message.role]} → {call.name}] {arguments}")
    return "\n".join(lines)
