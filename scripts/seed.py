"""Seed the platform with a sample document and kick off an eval run.

Usage:  python scripts/seed.py            (targets http://localhost:8000)
        BASE_URL=http://host:8000 python scripts/seed.py

Uses only the standard library so it runs without installing anything.
"""
from __future__ import annotations

import json
import os
import urllib.request

BASE = os.environ.get("BASE_URL", "http://localhost:8000")

DOC = """\
Acme Corp Employee Handbook

Refunds: Customers may request a refund within 30 days of purchase. Refunds are
processed to the original payment method within 5 business days.

Overtime: All overtime must be approved in advance by the employee's direct
manager. Unapproved overtime will not be compensated.

Remote work: Employees may work remotely up to 3 days per week. Fully remote
arrangements require VP approval.

Security: Production database access requires two-person approval and is logged.
"""

DATASET = [
    {"question": "What is the refund window?", "ground_truth": "30 days from purchase."},
    {"question": "Who approves overtime?", "ground_truth": "The employee's direct manager, in advance."},
    {"question": "How many days a week can employees work remotely?", "ground_truth": "Up to 3 days per week."},
    {"question": "What is the company's stock ticker symbol?"},  # unanswerable — tests hallucination
]


def post(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def main() -> None:
    doc = post("/api/documents", {"filename": "handbook.md", "content": DOC})
    print(f"Ingested document {doc['id']} ({doc['num_chunks']} chunks)")

    run = post(
        "/api/eval/runs",
        {
            "name": "handbook-eval",
            "dataset": DATASET,
            "config": {
                "top_k": 4,
                "metrics": [
                    "faithfulness",
                    "answer_relevance",
                    "context_precision",
                    "hallucination",
                    "context_recall",
                    "answer_correctness",
                ],
            },
        },
    )
    print(f"Started eval run {run['id']} over {run['total_items']} items.")
    print(f"Watch it live: {BASE}/  (or GET {BASE}/api/eval/runs/{run['id']})")


if __name__ == "__main__":
    main()
