"""Ingestion and vector retrieval over pgvector."""
from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Chunk, Document
from .chunking import chunk_text
from .embeddings import get_embedder


async def ingest_document(session: AsyncSession, filename: str, content: str) -> Document:
    """Chunk, embed and persist a document. Returns the created Document."""
    pieces = chunk_text(content)
    embeddings = get_embedder().embed(pieces) if pieces else []

    doc = Document(filename=filename, num_chunks=len(pieces))
    session.add(doc)
    await session.flush()  # populate doc.id

    for idx, (piece, vector) in enumerate(zip(pieces, embeddings)):
        session.add(
            Chunk(document_id=doc.id, chunk_index=idx, content=piece, embedding=vector)
        )

    await session.commit()
    await session.refresh(doc)
    return doc


async def retrieve(session: AsyncSession, query: str, top_k: int) -> list[str]:
    """Return the top_k chunk texts most similar to `query` (cosine distance)."""
    query_vec = get_embedder().embed([query])[0]
    stmt = (
        select(Chunk.content)
        .order_by(Chunk.embedding.cosine_distance(query_vec))
        .limit(top_k)
    )
    rows = await session.execute(stmt)
    return [row[0] for row in rows.all()]
