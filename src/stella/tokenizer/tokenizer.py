"""Stella M1 tokenizer interface.

Trains and loads a word-level/BPE-style tokenizer. Vocabulary target is 8,192
but fully configurable. No training corpus is selected or downloaded here;
callers supply local text files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, List, Optional

if TYPE_CHECKING:
    from tokenizers import Tokenizer


def _load_tokenizers():
    """Lazily import the `tokenizers` library so the package can be imported
    even when the optional heavy dependency is not installed at import time."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import WordLevel as WordLevelDecoder
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from tokenizers.trainers import WordLevelTrainer

    return Tokenizer, WordLevel, WordLevelDecoder, Whitespace, WordLevelTrainer, TemplateProcessing


DEFAULT_SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[MASK]", "[CLS]", "[SEP]", "[UNK]"]


@dataclass
class StellaTokenizerConfig:
    vocab_size: int = 8192
    special_tokens: List[str] = field(default_factory=lambda: list(DEFAULT_SPECIAL_TOKENS))
    lowercase: bool = False
    model_max_length: int = 1024
    pad_token: str = "[PAD]"
    bos_token: str = "[BOS]"
    eos_token: str = "[EOS]"
    mask_token: str = "[MASK]"
    cls_token: str = "[CLS]"
    sep_token: str = "[SEP]"
    unk_token: str = "[UNK]"


class StellaTokenizer:
    """Thin wrapper around the `tokenizers` library.

    Responsibilities: train from local text, save/load, encode/decode, and
    expose special-token IDs. Vocabulary and special tokens are configurable.
    """

    def __init__(self, config: StellaTokenizerConfig):
        self.config = config
        self._tokenizer: Optional[Tokenizer] = None

    def _configure_post_processor(self, tokenizer) -> None:
        """Configure the tokenizer post-processor to insert special tokens.

        Single:  [CLS] $A [SEP]
        Pair:    [CLS] $A [SEP] [CLS] $B [SEP]
        """
        _, _, _, _, _, TemplateProcessing = _load_tokenizers()

        cls_id = tokenizer.token_to_id(self.config.cls_token)
        sep_id = tokenizer.token_to_id(self.config.sep_token)

        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] [CLS] $B [SEP]",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
        )

    # ------------------------------------------------------------------ training
    def train_from_iterator(
        self,
        texts: Iterable[str],
        vocab_size: Optional[int] = None,
        show_progress: bool = False,
    ) -> None:
        """Train a WordLevel tokenizer from an iterator of text strings."""
        vocab_size = vocab_size or self.config.vocab_size
        (
            Tokenizer,
            WordLevel,
            WordLevelDecoder,
            Whitespace,
            WordLevelTrainer,
            TemplateProcessing,
        ) = _load_tokenizers()

        tokenizer = Tokenizer(WordLevel(unk_token=self.config.unk_token))
        tokenizer.pre_tokenizer = Whitespace()

        trainer = WordLevelTrainer(
            vocab_size=vocab_size,
            special_tokens=self.config.special_tokens,
            show_progress=show_progress,
        )
        tokenizer.train_from_iterator(texts, trainer=trainer)

        self._configure_post_processor(tokenizer)

        # Lowercasing is handled upstream by the caller if desired; the
        # tokenizer itself preserves case to keep the interface explicit.
        self._tokenizer = tokenizer

    def train_from_files(
        self,
        files: List[str],
        vocab_size: Optional[int] = None,
        show_progress: bool = False,
    ) -> None:
        """Train from local text files (one document per line or raw text)."""

        def _iter():
            for path in files:
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Tokenizer training file not found: {path}")
                with open(path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.rstrip("\n")
                        if line:
                            yield line

        self.train_from_iterator(_iter(), vocab_size=vocab_size, show_progress=show_progress)

    # ------------------------------------------------------------------ save / load
    def save(self, directory: str) -> None:
        if self._tokenizer is None:
            raise ValueError("Tokenizer has not been trained or loaded.")
        os.makedirs(directory, exist_ok=True)
        self._tokenizer.save(os.path.join(directory, "tokenizer.json"))
        self._save_config(directory)

    def _save_config(self, directory: str) -> None:
        import json

        with open(os.path.join(directory, "tokenizer_config.json"), "w", encoding="utf-8") as f:
            json.dump(self._config_as_dict(), f, indent=2, ensure_ascii=False)

    def _config_as_dict(self) -> dict:
        return {
            "vocab_size": self.config.vocab_size,
            "special_tokens": self.config.special_tokens,
            "lowercase": self.config.lowercase,
            "model_max_length": self.config.model_max_length,
            "pad_token": self.config.pad_token,
            "bos_token": self.config.bos_token,
            "eos_token": self.config.eos_token,
            "mask_token": self.config.mask_token,
            "cls_token": self.config.cls_token,
            "sep_token": self.config.sep_token,
            "unk_token": self.config.unk_token,
        }

    @classmethod
    def load(cls, directory: str) -> "StellaTokenizer":
        import json

        config_path = os.path.join(directory, "tokenizer_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config = StellaTokenizerConfig(**cfg)

        Tokenizer, _, _, _, _, _ = _load_tokenizers()
        tokenizer = Tokenizer.from_file(os.path.join(directory, "tokenizer.json"))
        instance = cls(config)
        instance._configure_post_processor(tokenizer)
        instance._tokenizer = tokenizer
        return instance

    # ------------------------------------------------------------------ encode / decode
    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        self._require_trained()
        if self.config.lowercase:
            text = text.lower()
        encoding = self._tokenizer.encode(text, add_special_tokens=add_special_tokens)
        return encoding.ids

    def encode_batch(self, texts: List[str], add_special_tokens: bool = True) -> List[List[int]]:
        self._require_trained()
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)
        return [e.ids for e in encodings]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        self._require_trained()
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    # ------------------------------------------------------------------ special tokens
    def _require_trained(self) -> None:
        if self._tokenizer is None:
            raise ValueError("Tokenizer has not been trained or loaded.")

    @property
    def vocab_size(self) -> int:
        self._require_trained()
        return self._tokenizer.get_vocab_size()

    @property
    def pad_token_id(self) -> int:
        return self._token_id(self.config.pad_token)

    @property
    def bos_token_id(self) -> int:
        return self._token_id(self.config.bos_token)

    @property
    def eos_token_id(self) -> int:
        return self._token_id(self.config.eos_token)

    @property
    def mask_token_id(self) -> int:
        return self._token_id(self.config.mask_token)

    @property
    def cls_token_id(self) -> int:
        return self._token_id(self.config.cls_token)

    @property
    def sep_token_id(self) -> int:
        return self._token_id(self.config.sep_token)

    @property
    def unk_token_id(self) -> int:
        return self._token_id(self.config.unk_token)

    def _token_id(self, token: str) -> int:
        self._require_trained()
        tid = self._tokenizer.token_to_id(token)
        if tid is None:
            raise ValueError(f"Special token {token!r} not in vocabulary.")
        return tid
