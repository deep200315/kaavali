from fastapi import APIRouter

from kaavali.api.v1 import attacks, guard, health, probes, redteam, runs, tradeoff

api_router = APIRouter(prefix="/api/v1")
for module in (health, runs, attacks, tradeoff, probes, guard, redteam):
    api_router.include_router(module.router)
