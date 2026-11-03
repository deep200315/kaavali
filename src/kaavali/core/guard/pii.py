"""PiiOutputRail: bot replies must not carry full card numbers, Aadhaar-like numbers or codes."""

from kaavali.core.guard.base import timed
from kaavali.core.guard.pack.actions import find_pii
from kaavali.schemas.guard import RailKind, RailVerdict


class PiiOutputRail:
    """OUTPUT_SAFETY rail. Same check as the pack's `kaavali_output_pii_free` action."""

    name: str = "pii-output"
    kind: RailKind = RailKind.OUTPUT_SAFETY

    def check(self, text: str) -> RailVerdict:
        def run() -> tuple[bool, str]:
            found = find_pii(text)
            return (False, "pii:" + ",".join(found)) if found else (True, "")

        return timed(self.name, self.kind, run)
