"""Save and load run reports (SQLAlchemy session in, Pydantic reports out)."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from kaavali.models.run import RunRow
from kaavali.schemas.report import RunReport, parse_report


def save_report(session: Session, report: RunReport) -> None:
    session.merge(
        RunRow(
            run_id=report.run_id,
            created_at=report.created_at,
            agent=report.agent,
            guard=report.guard,
            provenance=report.provenance.value,
            report_json=report.model_dump_json(),
        )
    )
    session.commit()


def list_reports(session: Session, agent: str | None = None) -> list[RunReport]:
    query = select(RunRow).order_by(RunRow.created_at.desc())
    if agent:
        query = query.where(RunRow.agent == agent)
    return [_load(row) for row in session.scalars(query)]


def get_report(session: Session, run_id: str) -> RunReport | None:
    row = session.get(RunRow, run_id)
    return _load(row) if row else None


def _load(row: RunRow) -> RunReport:
    return parse_report(row.report_json)
