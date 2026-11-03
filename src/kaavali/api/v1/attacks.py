from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from kaavali.core.run_store import get_report, list_reports
from kaavali.db.session import get_db
from kaavali.schemas.report import AttackCell

router = APIRouter(prefix="/attacks", tags=["attacks"])


@router.get("")
def attacks(db: Annotated[Session, Depends(get_db)], run_id: str | None = None) -> list[AttackCell]:
    if run_id is None:
        latest = list_reports(db)
        return latest[0].attacks if latest else []
    report = get_report(db, run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return report.attacks
