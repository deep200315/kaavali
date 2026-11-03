"""Dependencies shared by the API routes."""

from typing import Annotated

from fastapi import Depends, HTTPException

from kaavali.config import Settings, get_settings


def fakes_only(settings: Annotated[Settings, Depends(get_settings)]) -> Settings:
    """The try-it routes run scripted components only. They refuse (409) on a server configured
    for real model calls, which is any `KAAVALI_HARD_LIMIT` above 0."""
    if settings.hard_limit != 0:
        raise HTTPException(
            status_code=409,
            detail="try-it routes run scripted fakes only; this server allows real model calls "
            "(KAAVALI_HARD_LIMIT > 0)",
        )
    return settings


FakesOnly = Annotated[Settings, Depends(fakes_only)]
