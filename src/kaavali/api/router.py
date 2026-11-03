from fastapi import APIRouter

from kaavali.api.v1 import attacks, health, runs, tradeoff

api_router = APIRouter(prefix="/api/v1")
for module in (health, runs, attacks, tradeoff):
    api_router.include_router(module.router)
