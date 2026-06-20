"""Thin async wrapper around the Anthropic SDK.

Two surfaces:
  * `generate()`     — produce a grounded RAG answer from retrieved context.
  * `judge()`        — run an LLM-as-judge call with a strict structured output.

Keeping every LLM call behind this module means the rest of the codebase
never imports the SDK directly, model IDs live in one place, and swapping the
provider later is a single-file change.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TypeVar

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from ..config import settings

T = TypeVar("T", bound=BaseModel)


@lru_cache
def _client() -> AsyncAnthropic:
    # Resolves ANTHROPIC_API_KEY from the environment when api_key is falsy.
    return AsyncAnthropic(api_key=settings.anthropic_api_key or None)


_ANSWER_SYSTEM = (
    "You are a retrieval-augmented question answering system. Answer the user's "
    "question using ONLY the provided context passages. If the context does not "
    "contain the answer, say you don't have enough information. Be concise and "
    "do not add facts that are not supported by the context. Respond with the "
    "final answer only — no preamble."
)


async def generate(question: str, contexts: list[str]) -> str:
    """Generate an answer grounded in the retrieved context passages."""
    joined = "\n\n".join(f"[Passage {i + 1}]\n{c}" for i, c in enumerate(contexts))
    user = f"Context passages:\n{joined}\n\nQuestion: {question}"

    resp = await _client().messages.create(
        model=settings.generator_model,
        max_tokens=1024,
        system=_ANSWER_SYSTEM,
        messages=[{"role": "user", "content": user}],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


async def judge(system: str, user: str, schema: type[T]) -> T:
    """Run a judge call constrained to `schema` via structured outputs.

    Adaptive thinking is enabled so the judge reasons before scoring; the
    visible output is still constrained to the schema.
    """
    resp = await _client().messages.parse(
        model=settings.judge_model,
        max_tokens=2048,
        thinking={"type": "adaptive"},
        system=system,
        messages=[{"role": "user", "content": user}],
        output_format=schema,
    )
    if resp.parsed_output is None:
        raise RuntimeError(f"Judge returned no structured output (stop_reason={resp.stop_reason})")
    return resp.parsed_output
