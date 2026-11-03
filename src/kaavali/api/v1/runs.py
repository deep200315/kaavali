from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session

from kaavali.core.report import render_markdown, summarize
from kaavali.core.run_store import get_report, list_reports
from kaavali.db.session import get_db
from kaavali.schemas.dashboard import RunSummary
from kaavali.schemas.report import RunReport

router = APIRouter(prefix="/runs", tags=["runs"])
DB = Annotated[Session, Depends(get_db)]


class MarkdownOut(BaseModel):
    markdown: str


def _report_or_404(db: Session, run_id: str) -> RunReport:
    report = get_report(db, run_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"run {run_id} not found")
    return report


@router.get("")
def runs(db: DB, agent: str | None = None) -> list[RunSummary]:
    summaries = [summarize(r) for r in list_reports(db, agent)]
    return sorted(summaries, key=lambda s: -1.0 if s.pass_k is None else s.pass_k, reverse=True)


@router.get("/{run_id}")
def run(db: DB, run_id: str) -> RunReport:
    return _report_or_404(db, run_id)


@router.get("/{run_id}/markdown")
def run_markdown(db: DB, run_id: str) -> MarkdownOut:
    return MarkdownOut(markdown=render_markdown(_report_or_404(db, run_id)))
