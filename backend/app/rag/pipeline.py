"""The RAG pipeline: retrieve context, then generate a grounded answer."""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.ext.asyncio import AsyncSession

from ..llm import client as llm
from . import store


@dataclass
class RagResult:
    answer: str
    contexts: list[str]


async def run(session: AsyncSession, question: str, top_k: int) -> RagResult:
    contexts = await store.retrieve(session, question, top_k)
    answer = await llm.generate(question, contexts)
    return RagResult(answer=answer, contexts=contexts)
