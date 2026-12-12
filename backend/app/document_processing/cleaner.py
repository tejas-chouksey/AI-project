"""Text cleaning and Markdown table formatting utilities for budget PDFs."""

import re


def clean_text(raw_text: str) -> str:
    """Clean extracted PDF page text while preserving financial numbers and paragraphs."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "")

    # Join line-wrapped lowercase words (e.g., "expen-\nditure") without touching "2026-27".
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    normalized = "\n".join(cleaned_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def clean_cell(value: str | None) -> str:
    """Normalize a single PDF table cell for safe Markdown rendering."""
    if value is None:
        return ""
    text = value.replace("\u00a0", " ").replace("\r\n", " ").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("|", "\\|")


def table_to_markdown(rows: list[list[str | None]]) -> str:
    """Convert a 2D list of table cells into a Markdown table string."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        normalized_row = [clean_cell(cell) for cell in row]
        if any(cell for cell in normalized_row):
            cleaned_rows.append(normalized_row)

    if len(cleaned_rows) < 2:
        # Single-row blocks are usually captions or layout artifacts, not full tables.
        return ""

    max_cols = max(len(row) for row in cleaned_rows)
    if max_cols < 2:
        return ""

    padded_rows = [row + [""] * (max_cols - len(row)) for row in cleaned_rows]

    # Remove columns that are completely empty across every row.
    non_empty_col_indices = [
        col_idx
        for col_idx in range(max_cols)
        if any(row[col_idx] for row in padded_rows)
    ]
    if len(non_empty_col_indices) < 2:
        return ""

    trimmed_rows = [[row[idx] for idx in non_empty_col_indices] for row in padded_rows]
    header = trimmed_rows[0]
    separator = ["---"] * len(header)
    body = trimmed_rows[1:]

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
        *["| " + " | ".join(row) + " |" for row in body],
    ]
    return "\n".join(lines)
