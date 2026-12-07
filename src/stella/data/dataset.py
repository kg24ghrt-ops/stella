"""Generic dataset interfaces for Stella M1.

No training corpus is selected, downloaded, or hardcoded here. Callers supply
local text and sentence-pair files via configurable paths. Interfaces perform
validation for malformed records, missing fields, duplicate examples, and
invalid token IDs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence

import torch
from torch.utils.data import Dataset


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
                    raise DatasetError(f"Invalid label (not int) in row: {row}") from None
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


def load_contrastive_dataset(
    path: str,
    config: Optional[DataConfig] = None,
) -> List[SentencePairExample]:
    """Load contrastive pairs from a JSONL file.

    Each line is a JSON object with required ``anchor`` and ``positive`` text
    fields and an optional ``id``. Validates every record and raises
    ``DatasetError`` for malformed or empty examples unless ``skip_invalid`` is
    set.
    """
    config = config or DataConfig()
    examples: List[SentencePairExample] = []
    seen_ids = set()

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                if config.skip_invalid:
                    continue
                raise DatasetError(f"Empty line {line_no} in {path}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if config.skip_invalid:
                    continue
                raise DatasetError(
                    f"Invalid JSON at line {line_no} in {path}: {exc}"
                ) from None
            if not isinstance(record, dict):
                if config.skip_invalid:
                    continue
                raise DatasetError(
                    f"Record at line {line_no} is not a JSON object: {record!r}"
                )
            anchor = (record.get("anchor") or "").strip()
            positive = (record.get("positive") or "").strip()
            if not anchor or not positive:
                if config.skip_invalid:
                    continue
                raise DatasetError(
                    f"Missing 'anchor' or 'positive' at line {line_no} in {path}"
                )
            ex_id = record.get("id") or _example_id(anchor + "\x00" + positive)
            if ex_id in seen_ids:
                if config.skip_invalid:
                    continue
                raise DatasetError(f"Duplicate example id: {ex_id}")
            seen_ids.add(ex_id)
            examples.append(
                SentencePairExample(
                    id=ex_id, text_a=anchor, text_b=positive, label=None
                )
            )

    if config.max_examples is not None:
        examples = examples[: config.max_examples]
    return examples


def build_contrastive_dataset(
    path: str,
    tokenizer,
    max_seq_length: int = 128,
    config: Optional[DataConfig] = None,
) -> TokenizedPairDataset:
    """Load contrastive pairs from JSONL and tokenize them."""
    examples = load_contrastive_dataset(path, config)
    return TokenizedPairDataset(
        examples, tokenizer, max_seq_length=max_seq_length, include_labels=False
    )


def validate_token_ids(ids: Sequence[int], vocab_size: int, allow_special: bool = True) -> None:
    """Validate that all token IDs are within [0, vocab_size)."""
    for i, tid in enumerate(ids):
        if not isinstance(tid, int) or tid < 0 or tid >= vocab_size:
            raise ValueError(f"Invalid token ID at position {i}: {tid!r} (vocab_size={vocab_size})")


def batch_iterable(examples: Sequence, batch_size: int, shuffle: bool = False) -> Iterator[List]:
    """Yield batches of examples. Deterministic order unless shuffle=True."""
    import random

    indices = list(range(len(examples)))
    if shuffle:
        indices = random.sample(indices, len(indices))
    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield [examples[i] for i in batch_idx]


# --------------------------------------------------------------------------- #
# Tokenized datasets (bridge raw text -> token-id tensors for the Trainer)
# --------------------------------------------------------------------------- #


class TokenizedTextDataset(Dataset):
    """Tokenizes plain-text examples for MLM training.

    Each document is encoded fully and split into contiguous blocks of
    ``max_seq_length`` tokens. Long documents therefore contribute multiple
    training examples instead of being truncated. Returns dicts with an
    ``input_ids`` tensor; the MLM collator adds dynamic masking labels.
    """

    def __init__(
        self,
        examples: Sequence[TextExample],
        tokenizer,
        max_seq_length: int = 128,
    ):
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        # Each block is (source_index, token_ids) so long documents contribute
        # multiple training examples.
        self.blocks: List[tuple] = []
        for src_idx, example in enumerate(examples):
            ids = self.tokenizer.encode(example.text, add_special_tokens=True)
            # Split into contiguous blocks of max_seq_length.
            for start in range(0, len(ids), max_seq_length):
                chunk = ids[start : start + max_seq_length]
                self.blocks.append((src_idx, chunk))

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        _, ids = self.blocks[idx]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.ones(len(ids), dtype=torch.long),
        }


class TokenizedPairDataset(Dataset):
    """Tokenizes sentence-pair examples for contrastive / pair training.

    Returns dicts with ``input_ids_a``, ``attention_mask_a``, ``input_ids_b``,
    ``attention_mask_b`` tensors, plus an optional ``label`` tensor when the
    examples carry labels.
    """

    def __init__(
        self,
        examples: Sequence[SentencePairExample],
        tokenizer,
        max_seq_length: int = 128,
        include_labels: bool = False,
    ):
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.include_labels = include_labels

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        ids_a = self.tokenizer.encode(ex.text_a, add_special_tokens=True)[: self.max_seq_length]
        ids_b = self.tokenizer.encode(ex.text_b, add_special_tokens=True)[: self.max_seq_length]
        item: Dict[str, torch.Tensor] = {
            "input_ids_a": torch.tensor(ids_a, dtype=torch.long),
            "attention_mask_a": torch.ones(len(ids_a), dtype=torch.long),
            "input_ids_b": torch.tensor(ids_b, dtype=torch.long),
            "attention_mask_b": torch.ones(len(ids_b), dtype=torch.long),
        }
        if self.include_labels and ex.label is not None:
            item["label"] = torch.tensor(ex.label, dtype=torch.long)
        return item


def build_text_dataset(
    path: str, tokenizer, max_seq_length: int, config: Optional[DataConfig] = None
) -> TokenizedTextDataset:
    """Load a text dataset from disk and tokenize it for MLM training.

    Documents are split into contiguous blocks of ``max_seq_length`` tokens,
    so long documents contribute multiple training examples.
    """
    examples = load_text_dataset(path, config)
    return TokenizedTextDataset(examples, tokenizer, max_seq_length=max_seq_length)


def build_pair_dataset(
    path: str,
    tokenizer,
    max_seq_length: int,
    include_labels: bool = False,
    config: Optional[DataConfig] = None,
) -> TokenizedPairDataset:
    """Load a sentence-pair dataset from disk and tokenize it."""
    examples = load_sentence_pair_dataset(path, config)
    return TokenizedPairDataset(examples, tokenizer, max_seq_length=max_seq_length, include_labels=include_labels)


# --------------------------------------------------------------------------- #
# Collators
# --------------------------------------------------------------------------- #


def _pad_sequences(sequences: List[torch.Tensor], pad_id: int) -> torch.Tensor:
    """Pad a list of 1D token-id tensors to the max length in the batch."""
    max_len = max(s.shape[0] for s in sequences)
    padded = torch.full((len(sequences), max_len), pad_id, dtype=sequences[0].dtype)
    for i, s in enumerate(sequences):
        padded[i, : s.shape[0]] = s
    return padded


def contrastive_collator(pad_id: int):
    """Collator for contrastive sentence-pair training.

    Pads ``input_ids_a`` and ``input_ids_b`` and sets ``labels`` to
    ``arange(batch_size)`` so row ``i``'s positive partner is column ``i``.
    """

    def collate(features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids_a = _pad_sequences([f["input_ids_a"] for f in features], pad_id)
        input_ids_b = _pad_sequences([f["input_ids_b"] for f in features], pad_id)
        attention_mask_a = _pad_sequences([f["attention_mask_a"] for f in features], 0)
        attention_mask_b = _pad_sequences([f["attention_mask_b"] for f in features], 0)
        batch_size = input_ids_a.shape[0]
        labels = torch.arange(batch_size, dtype=torch.long)
        return {
            "input_ids_a": input_ids_a,
            "attention_mask_a": attention_mask_a,
            "input_ids_b": input_ids_b,
            "attention_mask_b": attention_mask_b,
            "labels": labels,
        }

    return collate


def classification_collator(pad_id: int):
    """Collator for sentence-pair classification training.

    Pads ``input_ids_a`` and ``input_ids_b`` and stacks ``label``.
    """

    def collate(features: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids_a = _pad_sequences([f["input_ids_a"] for f in features], pad_id)
        input_ids_b = _pad_sequences([f["input_ids_b"] for f in features], pad_id)
        attention_mask_a = _pad_sequences([f["attention_mask_a"] for f in features], 0)
        attention_mask_b = _pad_sequences([f["attention_mask_b"] for f in features], 0)
        labels = torch.stack([f["label"] for f in features])
        return {
            "input_ids_a": input_ids_a,
            "attention_mask_a": attention_mask_a,
            "input_ids_b": input_ids_b,
            "attention_mask_b": attention_mask_b,
            "labels": labels,
        }

    return collate
