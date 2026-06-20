"""Pydantic request/response schemas for the public API."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


# ---- documents ----
class IngestRequest(BaseModel):
    filename: str = Field(..., examples=["handbook.md"])
    content: str = Field(..., description="Raw document text to chunk, embed and index.")


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    num_chunks: int
    created_at: datetime


# ---- eval runs ----
class DatasetItem(BaseModel):
    question: str
    ground_truth: str | None = None


class EvalRunConfig(BaseModel):
    top_k: int = 4
    metrics: list[str] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevance",
            "context_precision",
            "hallucination",
        ]
    )


class CreateEvalRunRequest(BaseModel):
    name: str
    dataset: list[DatasetItem]
    config: EvalRunConfig = Field(default_factory=EvalRunConfig)


class EvalItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    question: str
    ground_truth: str | None
    generated_answer: str | None
    retrieved_contexts: list
    scores: dict
    status: str
    error: str | None


class EvalRunOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    status: str
    config: dict
    total_items: int
    completed_items: int
    aggregate_scores: dict
    error: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class EvalRunDetail(EvalRunOut):
    items: list[EvalItemOut]
