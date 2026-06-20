"""Evaluate a single RAG output across the requested metrics, concurrently."""
from __future__ import annotations

import asyncio

from . import metrics


async def evaluate_item(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str | None,
    metric_names: list[str],
) -> dict[str, dict]:
    """Run the requested metrics for one item. Returns {metric_name: result_dict}.

    Metrics run concurrently. Ground-truth metrics are skipped (with a note)
    when no reference answer is provided. A metric that raises is captured as
    an error rather than failing the whole item.
    """
    selected: list[str] = []
    results: dict[str, dict] = {}

    for name in metric_names:
        entry = metrics.REGISTRY.get(name)
        if entry is None:
            results[name] = {"score": None, "error": "unknown metric"}
            continue
        _, requires_gt = entry
        if requires_gt and not ground_truth:
            results[name] = {"score": None, "skipped": "no ground_truth provided"}
            continue
        selected.append(name)

    async def _run(name: str) -> tuple[str, dict]:
        fn, _ = metrics.REGISTRY[name]
        try:
            return name, await fn(question, answer, contexts, ground_truth)
        except Exception as exc:  # noqa: BLE001 — surface per-metric failures
            return name, {"score": None, "error": str(exc)}

    for name, result in await asyncio.gather(*(_run(n) for n in selected)):
        results[name] = result

    return results
