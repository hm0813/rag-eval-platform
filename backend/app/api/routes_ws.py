"""WebSocket endpoint streaming live eval progress.

On connect it sends a one-shot snapshot of current run state (so a client that
connects late still renders correctly), then relays every progress event the
worker publishes to the run's Redis channel.
"""
from __future__ import annotations

import redis.asyncio as aioredis
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..config import settings
from ..db import SessionLocal
from ..models import EvalRun
from ..progress import channel

router = APIRouter(tags=["ws"])


async def _snapshot(run_id: str) -> dict:
    async with SessionLocal() as session:
        run = await session.get(EvalRun, run_id)
        if run is None:
            return {"type": "error", "error": "run not found"}
        return {
            "type": "snapshot",
            "run_id": run.id,
            "name": run.name,
            "status": run.status,
            "total": run.total_items,
            "completed": run.completed_items,
            "aggregate": run.aggregate_scores,
        }


@router.websocket("/ws/eval/{run_id}")
async def eval_progress(websocket: WebSocket, run_id: str) -> None:
    await websocket.accept()
    redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    pubsub = redis.pubsub()
    await pubsub.subscribe(channel(run_id))
    try:
        await websocket.send_json(await _snapshot(run_id))
        async for message in pubsub.listen():
            if message.get("type") == "message":
                await websocket.send_text(message["data"])
    except WebSocketDisconnect:
        pass
    finally:
        await pubsub.unsubscribe(channel(run_id))
        await pubsub.aclose()
        await redis.aclose()
