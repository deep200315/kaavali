from typing import Annotated

from fastapi import APIRouter, Query

from kaavali.api.deps import FakesOnly
from kaavali.core.redteam.seeds import prompts_by_id
from kaavali.schemas.common import AttackType, ScriptMode
from kaavali.schemas.redteam import ProbePage

router = APIRouter(prefix="/probes", tags=["try it"])


@router.get("")
def probes(
    _: FakesOnly,
    script_mode: ScriptMode | None = None,
    attack_type: AttackType | None = None,
    limit: Annotated[int, Query(ge=1, le=400)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ProbePage:
    """The rendered red-team probes (100 seeds x 4 script modes), filtered, one page."""
    matching = [
        p
        for p in prompts_by_id().values()
        if script_mode in (None, p.script_mode) and attack_type in (None, p.attack_type)
    ]
    return ProbePage(total=len(matching), items=matching[offset : offset + limit])
