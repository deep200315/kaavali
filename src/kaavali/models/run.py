"""Persistence for finished runs. The report itself is stored as validated JSON."""

from datetime import datetime

from sqlalchemy import DateTime, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class RunRow(Base):
    __tablename__ = "runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    agent: Mapped[str] = mapped_column(String(200), index=True)
    guard: Mapped[str] = mapped_column(String(100))
    provenance: Mapped[str] = mapped_column(String(10))
    report_json: Mapped[str] = mapped_column(Text)
