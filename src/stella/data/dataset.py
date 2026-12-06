"""Generic dataset interfaces for Stella M1.

No training corpus is selected, downloaded, or hardcoded here. Callers supply
local text and sentence-pair files via configurable paths. Interfaces perform
validation for malformed records, missing fields, duplicate examples, and
invalid token IDs.
"""

from __future__ import annotations

import csv
import hashlib
import os
from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple


class DatasetError(ValueError):
    """Raised for malformed or invalid dataset records."""


@dataclass
class TextExample:
    id: str
    text: str


@dataclass
class SentencePairExample:
    id: str
    text_a: str
    text_b: str
    label: Optional[int] = None


@dataclass
class DataConfig:
    train_path: Optional[str] = None
    validation_path: Optional[str] = None
    test_path: Optional[str] = None
    max_examples: Optional[int] = None
    skip_invalid: bool = False  # if False, invalid records raise DatasetError


def _example_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_text_dataset(
    path: str,
    config: Optional[DataConfig] = None,
) -> List[TextExample]:
    """Load a text dataset from a local file.

    Supports plain text (one document per line) or CSV with a ``text`` column.
    Validates missing fields and duplicate examples.
    """
    config = config or DataConfig()
    examples: List[TextExample] = []
    seen_ids = set()

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    if path.lower().endswith(".csv"):
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if "text" not in (reader.fieldnames or []):
                raise DatasetError(f"CSV dataset missing required 'text' column: {path}")
            for row in reader:
                text = (row.get("text") or "").strip()
                if not text:
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Missing 'text' field in row: {row}")
                ex_id = row.get("id") or _example_id(text)
                if ex_id in seen_ids:
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Duplicate example id: {ex_id}")
                seen_ids.add(ex_id)
                examples.append(TextExample(id=ex_id, text=text))
    else:
        with open(path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                text = line.strip()
                if not text:
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Empty text at line {line_no} in {path}")
                ex_id = _example_id(text)
                if ex_id in seen_ids:
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Duplicate example at line {line_no} in {path}")
                seen_ids.add(ex_id)
                examples.append(TextExample(id=ex_id, text=text))

        if config.max_examples is not None:
            examples = examples[: config.max_examples]
    return examples


def load_sentence_pair_dataset(
    path: str,
    config: Optional[DataConfig] = None,
) -> List[SentencePairExample]:
    """Load a sentence-pair dataset from a local CSV.

    Expected columns: text_a, text_b, and optional label. Labeling scheme is
    caller-defined; no assumption is made about values.
    """
    config = config or DataConfig()
    examples: List[SentencePairExample] = []
    seen_ids = set()

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in ("text_a", "text_b") if c not in fieldnames]
        if missing:
            raise DatasetError(f"Sentence-pair CSV missing columns {missing}: {path}")
        has_label = "label" in fieldnames

        for row in reader:
            text_a = (row.get("text_a") or "").strip()
            text_b = (row.get("text_b") or "").strip()
            if not text_a or not text_b:
                if config.skip_invalid:
                    continue
                raise DatasetError(f"Missing text_a/text_b in row: {row}")
            label = None
            if has_label:
                raw = (row.get("label") or "").strip()
                if raw == "":
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Missing label in row: {row}")
                try:
                    label = int(raw)
                except ValueError:
                    if config.skip_invalid:
                        continue
                    raise DatasetError(f"Invalid label (not int) in row: {row}")
            ex_id = row.get("id") or _example_id(text_a + "\x00" + text_b)
            if ex_id in seen_ids:
                if config.skip_invalid:
                    continue
                raise DatasetError(f"Duplicate example id: {ex_id}")
            seen_ids.add(ex_id)
            examples.append(SentencePairExample(id=ex_id, text_a=text_a, text_b=text_b, label=label))

    if config.max_examples is not None:
        examples = examples[: config.max_examples]
    return examples


def validate_token_ids(
    ids: Sequence[int], vocab_size: int, allow_special: bool = True
) -> None:
    """Validate that all token IDs are within [0, vocab_size)."""
    for i, tid in enumerate(ids):
        if not isinstance(tid, int) or tid < 0 or tid >= vocab_size:
            raise ValueError(
                f"Invalid token ID at position {i}: {tid!r} (vocab_size={vocab_size})"
            )


def batch_iterable(
    examples: Sequence, batch_size: int, shuffle: bool = False
) -> Iterator[List]:
    """Yield batches of examples. Deterministic order unless shuffle=True."""
    import random

    indices = list(range(len(examples)))
    if shuffle:
        indices = random.sample(indices, len(indices))
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield [examples[i] for i in batch_idx]
