"""Document ingestion + management endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..db import get_session
from ..models import Document
from ..rag import store
from ..schemas import DocumentOut, IngestRequest

router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.post("", response_model=DocumentOut, status_code=201)
async def ingest(req: IngestRequest, session: AsyncSession = Depends(get_session)):
    return await store.ingest_document(session, req.filename, req.content)


@router.post("/upload", response_model=DocumentOut, status_code=201)
async def upload(file: UploadFile = File(...), session: AsyncSession = Depends(get_session)):
    raw = await file.read()
    text = raw.decode("utf-8", errors="ignore")
    return await store.ingest_document(session, file.filename or "upload.txt", text)


@router.get("", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_session)):
    rows = await session.execute(select(Document).order_by(Document.created_at.desc()))
    return rows.scalars().all()


@router.delete("/{document_id}", status_code=204)
async def delete_document(document_id: str, session: AsyncSession = Depends(get_session)):
    await session.execute(delete(Document).where(Document.id == document_id))
    await session.commit()
