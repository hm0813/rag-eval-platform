"""Redis pub/sub helpers for streaming live eval progress to WebSocket clients.

The worker publishes JSON events to ``eval:{run_id}``; the WebSocket endpoint
subscribes to that channel and relays them to the browser. This decouples the
worker process from the API process — exactly how the bulk-export pipeline this
is modeled on streamed progress.
"""
from __future__ import annotations

import json

import redis.asyncio as aioredis


def channel(run_id: str) -> str:
    return f"eval:{run_id}"


async def publish(redis: aioredis.Redis, run_id: str, event: dict) -> None:
    await redis.publish(channel(run_id), json.dumps(event))
