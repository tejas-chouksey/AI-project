"""Budget-specific query intent detection for metadata filtering and score boosting."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetQuerySignals:
    """Detected domain signals from a user's budget question."""

    preferred_doc_types: tuple[str, ...]
    prefer_tables: bool
    detected_topics: tuple[str, ...]


TAX_PATTERN = re.compile(
    r"\b(tax|income tax|slab|tds|tcs|rebate|deduction|surcharge|cess|customs|excise|gst|115bac|finance bill|capital gains)\b",
    re.IGNORECASE,
)
FISCAL_PATTERN = re.compile(
    r"\b(fiscal deficit|revenue deficit|primary deficit|frbm|gdp|borrowing|receipts|capex|capital expenditure|revenue expenditure|debt)\b",
    re.IGNORECASE,
)
SPEECH_PATTERN = re.compile(
    r"\b(speech|announce|announcement|scheme|kartavya|mission|shakti|msme|youth|farmer|infrastructure|park|corridor)\b",
    re.IGNORECASE,
)
NUMERIC_PATTERN = re.compile(
    r"\b(how much|total|crore|lakh|percent|percentage|rate|figure|table|compare|comparison|estimate|be|re|2024-25|2025-26|2026-27)\b",
    re.IGNORECASE,
)


def analyze_budget_query(query: str) -> BudgetQuerySignals:
    """Infer relevant document types and table preference from a user query."""
    preferred_types: list[str] = []
    topics: list[str] = []

    if TAX_PATTERN.search(query):
        preferred_types.append("tax_memo")
        topics.append("taxation")
    if FISCAL_PATTERN.search(query):
        preferred_types.extend(["budget_summary", "fiscal_policy"])
        topics.append("fiscal_indicators")
    if SPEECH_PATTERN.search(query):
        preferred_types.append("speech")
        topics.append("policy_announcements")

    prefer_tables = bool(NUMERIC_PATTERN.search(query))
    if prefer_tables:
        topics.append("numerical_data")

    # Preserve order while deduplicating.
    deduped_types = tuple(dict.fromkeys(preferred_types))
    deduped_topics = tuple(dict.fromkeys(topics))
    return BudgetQuerySignals(
        preferred_doc_types=deduped_types,
        prefer_tables=prefer_tables,
        detected_topics=deduped_topics,
    )
