"""Dataset loading and de-duplication shared by diagnostics and training."""

from __future__ import annotations

import json
import re
from pathlib import Path


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def dedup_rows(rows: list[dict]) -> tuple[list[dict], int, int]:
    """Keep the first occurrence of each normalized text.

    Returns (rows, removed_count, label_conflict_count).
    """
    seen: dict[str, int] = {}
    kept: list[dict] = []
    conflicts = 0
    for row in rows:
        key = normalize_text(row["text"])
        if key in seen:
            if seen[key] != row["label"]:
                conflicts += 1
            continue
        seen[key] = row["label"]
        kept.append(row)
    return kept, len(rows) - len(kept), conflicts
