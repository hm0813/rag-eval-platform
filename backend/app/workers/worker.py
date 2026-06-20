"""Arq worker: consumes eval-run jobs, executes the RAG + judge pipeline,
tracks job state in Postgres, and publishes live progress over Redis pub/sub.
"""
from __future__ import annotations

from datetime import datetime, timezone

import redis.asyncio as aioredis
from arq import cron  # noqa: F401  (available for future scheduled cleanups)
from arq.connections import RedisSettings
from sqlalchemy import select

from ..config import settings
from ..db import SessionLocal
from ..eval.runner import evaluate_item
from ..models import EvalItem, EvalRun
from ..progress import publish
from ..rag import pipeline


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aggregate(items: list[EvalItem]) -> dict:
    """Mean of each metric across items that produced a numeric score."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for item in items:
        for metric, result in (item.scores or {}).items():
            score = result.get("score") if isinstance(result, dict) else None
            if isinstance(score, (int, float)):
                sums[metric] = sums.get(metric, 0.0) + float(score)
                counts[metric] = counts.get(metric, 0) + 1
    return {m: round(sums[m] / counts[m], 4) for m in sums if counts[m]}


async def run_eval(ctx: dict, run_id: str) -> None:
    redis: aioredis.Redis = ctx["pub"]
    metric_names: list[str] = []

    async with SessionLocal() as session:
        run = await session.get(EvalRun, run_id)
        if run is None:
            return
        run.status = "running"
        run.started_at = _now()
        metric_names = run.config.get("metrics", [])
        top_k = int(run.config.get("top_k", settings.default_top_k))
        await session.commit()

        await publish(redis, run_id, {"type": "run_started", "total": run.total_items})

        items = (
            (await session.execute(select(EvalItem).where(EvalItem.run_id == run_id)))
            .scalars()
            .all()
        )

    completed = 0
    try:
        for index, item_ref in enumerate(items):
            async with SessionLocal() as session:
                item = await session.get(EvalItem, item_ref.id)
                item.status = "running"
                await session.commit()
                await publish(
                    redis,
                    run_id,
                    {"type": "item_started", "index": index, "question": item.question},
                )

                try:
                    rag = await pipeline.run(session, item.question, top_k)
                    scores = await evaluate_item(
                        item.question,
                        rag.answer,
                        rag.contexts,
                        item.ground_truth,
                        metric_names,
                    )
                    item.generated_answer = rag.answer
                    item.retrieved_contexts = rag.contexts
                    item.scores = scores
                    item.status = "completed"
                    event = {
                        "type": "item_completed",
                        "index": index,
                        "question": item.question,
                        "answer": rag.answer,
                        "contexts": rag.contexts,
                        "scores": scores,
                    }
                except Exception as exc:  # noqa: BLE001
                    item.status = "failed"
                    item.error = str(exc)
                    event = {"type": "item_failed", "index": index, "error": str(exc)}

                completed += 1
                run = await session.get(EvalRun, run_id)
                run.completed_items = completed
                await session.commit()

            event["completed"] = completed
            event["total"] = len(items)
            await publish(redis, run_id, event)

        async with SessionLocal() as session:
            fresh = (
                (await session.execute(select(EvalItem).where(EvalItem.run_id == run_id)))
                .scalars()
                .all()
            )
            aggregate = _aggregate(fresh)
            run = await session.get(EvalRun, run_id)
            run.aggregate_scores = aggregate
            run.status = "completed"
            run.finished_at = _now()
            await session.commit()

        await publish(redis, run_id, {"type": "run_completed", "aggregate": aggregate})

    except Exception as exc:  # noqa: BLE001 — mark the whole run failed
        async with SessionLocal() as session:
            run = await session.get(EvalRun, run_id)
            if run is not None:
                run.status = "failed"
                run.error = str(exc)
                run.finished_at = _now()
                await session.commit()
        await publish(redis, run_id, {"type": "run_failed", "error": str(exc)})


async def on_startup(ctx: dict) -> None:
    ctx["pub"] = aioredis.from_url(settings.redis_url)


async def on_shutdown(ctx: dict) -> None:
    await ctx["pub"].aclose()


class WorkerSettings:
    functions = [run_eval]
    on_startup = on_startup
    on_shutdown = on_shutdown
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    # Process multiple eval runs concurrently; metrics within a run already fan out.
    max_jobs = 4
