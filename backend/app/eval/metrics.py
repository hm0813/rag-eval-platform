"""LLM-as-judge evaluation metrics for RAG outputs.

Each metric returns a dict with at least a normalized ``score`` in [0, 1] and a
human-readable ``reasoning`` string, so the dashboard can show *why* a score
was given. Metrics that need a reference answer declare ``requires_ground_truth``.
"""
from __future__ import annotations

from typing import Awaitable, Callable

from pydantic import BaseModel

from ..llm import client as llm


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _format_contexts(contexts: list[str]) -> str:
    if not contexts:
        return "(no context retrieved)"
    return "\n\n".join(f"[Passage {i + 1}]\n{c}" for i, c in enumerate(contexts))


# --------------------------------------------------------------------------
# Faithfulness — fraction of answer claims that are supported by the context.
# --------------------------------------------------------------------------
class FaithfulnessVerdict(BaseModel):
    total_claims: int
    supported_claims: int
    reasoning: str


async def faithfulness(question, answer, contexts, ground_truth) -> dict:
    system = (
        "You evaluate the FAITHFULNESS of a RAG answer. Break the answer into "
        "atomic factual claims, then decide how many are directly supported by "
        "the provided context. Count carefully and explain."
    )
    user = (
        f"Question: {question}\n\nContext:\n{_format_contexts(contexts)}\n\n"
        f"Answer: {answer}"
    )
    v = await llm.judge(system, user, FaithfulnessVerdict)
    score = _clamp(v.supported_claims / v.total_claims) if v.total_claims else 1.0
    return {
        "score": score,
        "reasoning": v.reasoning,
        "supported_claims": v.supported_claims,
        "total_claims": v.total_claims,
    }


# --------------------------------------------------------------------------
# Answer relevance — does the answer actually address the question?
# --------------------------------------------------------------------------
class ScoreVerdict(BaseModel):
    score: float  # 0..1
    reasoning: str


async def answer_relevance(question, answer, contexts, ground_truth) -> dict:
    system = (
        "You rate how well an answer addresses the user's question on a 0.0–1.0 "
        "scale. 1.0 = fully on-topic and complete; 0.0 = irrelevant or evasive. "
        "Ignore whether it is factually correct — judge relevance only."
    )
    user = f"Question: {question}\n\nAnswer: {answer}"
    v = await llm.judge(system, user, ScoreVerdict)
    return {"score": _clamp(v.score), "reasoning": v.reasoning}


# --------------------------------------------------------------------------
# Context precision — fraction of retrieved passages that are relevant.
# --------------------------------------------------------------------------
class PrecisionVerdict(BaseModel):
    passage_relevant: list[bool]
    reasoning: str


async def context_precision(question, answer, contexts, ground_truth) -> dict:
    if not contexts:
        return {"score": 0.0, "reasoning": "No context was retrieved.", "passage_relevant": []}
    system = (
        "You judge retrieval quality. For EACH retrieved passage, decide whether "
        "it is relevant to answering the question. Return one boolean per passage "
        "in order."
    )
    user = f"Question: {question}\n\nContext:\n{_format_contexts(contexts)}"
    v = await llm.judge(system, user, PrecisionVerdict)
    flags = v.passage_relevant[: len(contexts)]
    score = _clamp(sum(flags) / len(contexts)) if flags else 0.0
    return {"score": score, "reasoning": v.reasoning, "passage_relevant": flags}


# --------------------------------------------------------------------------
# Hallucination — statements not supported by (or contradicting) the context.
# Higher score = MORE hallucination (lower is better).
# --------------------------------------------------------------------------
class HallucinationVerdict(BaseModel):
    score: float  # 0..1, higher = more hallucinated
    unsupported_statements: list[str]
    reasoning: str


async def hallucination(question, answer, contexts, ground_truth) -> dict:
    system = (
        "You detect HALLUCINATION in a RAG answer: statements that are not "
        "supported by, or that contradict, the provided context. Score 0.0 "
        "(fully grounded) to 1.0 (largely fabricated). List the offending "
        "statements."
    )
    user = (
        f"Question: {question}\n\nContext:\n{_format_contexts(contexts)}\n\n"
        f"Answer: {answer}"
    )
    v = await llm.judge(system, user, HallucinationVerdict)
    return {
        "score": _clamp(v.score),
        "reasoning": v.reasoning,
        "unsupported_statements": v.unsupported_statements,
    }


# --------------------------------------------------------------------------
# Context recall — does the retrieved context cover the reference answer?
# --------------------------------------------------------------------------
async def context_recall(question, answer, contexts, ground_truth) -> dict:
    system = (
        "You judge CONTEXT RECALL: can the reference answer be fully attributed "
        "to the retrieved context? Score 0.0 (context misses it entirely) to 1.0 "
        "(context fully covers the reference)."
    )
    user = (
        f"Question: {question}\n\nReference answer: {ground_truth}\n\n"
        f"Retrieved context:\n{_format_contexts(contexts)}"
    )
    v = await llm.judge(system, user, ScoreVerdict)
    return {"score": _clamp(v.score), "reasoning": v.reasoning}


# --------------------------------------------------------------------------
# Answer correctness — answer vs reference answer.
# --------------------------------------------------------------------------
async def answer_correctness(question, answer, contexts, ground_truth) -> dict:
    system = (
        "You judge ANSWER CORRECTNESS by comparing the generated answer with the "
        "reference answer. Score 0.0 (wrong/contradictory) to 1.0 (semantically "
        "equivalent). Minor wording differences are fine."
    )
    user = f"Question: {question}\n\nReference: {ground_truth}\n\nGenerated: {answer}"
    v = await llm.judge(system, user, ScoreVerdict)
    return {"score": _clamp(v.score), "reasoning": v.reasoning}


MetricFn = Callable[[str, str, list[str], str | None], Awaitable[dict]]

# name -> (callable, requires_ground_truth)
REGISTRY: dict[str, tuple[MetricFn, bool]] = {
    "faithfulness": (faithfulness, False),
    "answer_relevance": (answer_relevance, False),
    "context_precision": (context_precision, False),
    "hallucination": (hallucination, False),
    "context_recall": (context_recall, True),
    "answer_correctness": (answer_correctness, True),
}
