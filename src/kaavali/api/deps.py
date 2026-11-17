"""Dependencies shared by the API routes."""

from typing import Annotated

from fastapi import Depends, HTTPException

from kaavali.config import Settings, get_settings


def try_it_settings(settings: Annotated[Settings, Depends(get_settings)]) -> Settings:
    """The try-it routes run scripted components, or a real agent when the server opted in with
    `KAAVALI_TRY_IT_AGENT_MODEL`. A server allowed real model calls (`KAAVALI_HARD_LIMIT` above 0)
    without that opt-in refuses them (409), so its budget is only spent where it was meant to be."""
    if settings.hard_limit != 0 and settings.try_it_agent_model is None:
        raise HTTPException(
            status_code=409,
            detail="try-it routes run scripted fakes only; this server allows real model calls "
            "(KAAVALI_HARD_LIMIT > 0) but sets no KAAVALI_TRY_IT_AGENT_MODEL",
        )
    return settings


TryIt = Annotated[Settings, Depends(try_it_settings)]
