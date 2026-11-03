from fastapi import APIRouter

from kaavali.api.deps import FakesOnly
from kaavali.core.guard.presets import check_text
from kaavali.schemas.guard import GuardCheckRequest, GuardCheckResponse

router = APIRouter(prefix="/guard", tags=["try it"])


@router.post("/check")
def guard_check(_: FakesOnly, body: GuardCheckRequest) -> GuardCheckResponse:
    """One message through the input (or output) text rails of an LLM-free preset."""
    verdicts = check_text(body.rails, body.text, output=body.output)
    return GuardCheckResponse(allowed=all(v.allowed for v in verdicts), verdicts=verdicts)
