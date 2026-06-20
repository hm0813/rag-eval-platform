"""Eval-run endpoints: create (enqueues a worker job), list, and detail."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..db import get_session
from ..models import EvalItem, EvalRun
from ..queue import get_pool
from ..schemas import CreateEvalRunRequest, EvalRunDetail, EvalRunOut

router = APIRouter(prefix="/api/eval", tags=["eval"])


@router.post("/runs", response_model=EvalRunOut, status_code=201)
async def create_run(req: CreateEvalRunRequest, session: AsyncSession = Depends(get_session)):
    if not req.dataset:
        raise HTTPException(400, "dataset must contain at least one item")

    run = EvalRun(
        name=req.name,
        status="pending",
        config=req.config.model_dump(),
        total_items=len(req.dataset),
    )
    session.add(run)
    await session.flush()

    for entry in req.dataset:
        session.add(
            EvalItem(run_id=run.id, question=entry.question, ground_truth=entry.ground_truth)
        )
    await session.commit()
    await session.refresh(run)

    pool = await get_pool()
    await pool.enqueue_job("run_eval", run.id)
    return run


@router.get("/runs", response_model=list[EvalRunOut])
async def list_runs(session: AsyncSession = Depends(get_session)):
    rows = await session.execute(select(EvalRun).order_by(EvalRun.created_at.desc()))
    return rows.scalars().all()


@router.get("/runs/{run_id}", response_model=EvalRunDetail)
async def get_run(run_id: str, session: AsyncSession = Depends(get_session)):
    stmt = (
        select(EvalRun).where(EvalRun.id == run_id).options(selectinload(EvalRun.items))
    )
    run = (await session.execute(stmt)).scalar_one_or_none()
    if run is None:
        raise HTTPException(404, "run not found")
    return run
