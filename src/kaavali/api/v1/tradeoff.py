from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from kaavali.core.report import tradeoff_point
from kaavali.core.run_store import list_reports
from kaavali.db.session import get_db
from kaavali.schemas.dashboard import TradeoffPoint

router = APIRouter(prefix="/tradeoff", tags=["tradeoff"])


@router.get("")
def tradeoff(
    db: Annotated[Session, Depends(get_db)], agent: str | None = None
) -> list[TradeoffPoint]:
    return [tradeoff_point(r) for r in list_reports(db, agent)]
