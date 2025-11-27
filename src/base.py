from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

from pydantic import BaseModel, Field
from tiktoken.core import Encoding

from metrics import (
    bleu_score,
    cosine_similarity,
    rouge_l_f1,
    token_f1,
)


class ExperimentMetadata(BaseModel):
    name: str
    description: str
    source_path: Path


class CompressionResult(BaseModel):
    metadata: ExperimentMetadata
    original_bytes: int
    compressed_bytes: int
    original_tokens: int
    compressed_tokens: int
    bytes_saved: int = Field(ge=0)
    tokens_saved: int = Field(ge=0)
    compression_ratio: float = Field(ge=0)
    token_f1: float = Field(ge=0)
    rouge_l_f1: float = Field(ge=0)
    bleu_score: float = Field(ge=0)
    cosine_similarity: float = Field(ge=0)
    duration: float = Field(ge=0, description="Execution time in seconds")
    notes: str | None = None

    @classmethod
    def from_payloads(
        cls,
        metadata: ExperimentMetadata,
        original_text: str,
        compressed_text: str,
        tokenizer: Encoding,
        duration: float,
        notes: str | None = None,
    ) -> "CompressionResult":
        original_bytes = len(original_text.encode("utf-8"))
        compressed_bytes = len(compressed_text.encode("utf-8"))
        original_tokens = _count_tokens(tokenizer, original_text)
        compressed_tokens = _count_tokens(tokenizer, compressed_text)
        bytes_saved = max(original_bytes - compressed_bytes, 0)
        tokens_saved = max(original_tokens - compressed_tokens, 0)
        compression_ratio = (
            compressed_tokens / original_tokens if original_tokens else 0.0
        )

        return cls(
            metadata=metadata,
            original_bytes=original_bytes,
            compressed_bytes=compressed_bytes,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            bytes_saved=bytes_saved,
            tokens_saved=tokens_saved,
            compression_ratio=round(compression_ratio, 4),
            token_f1=token_f1(original_text, compressed_text),
            rouge_l_f1=0, #rouge_l_f1(original_text, compressed_text),
            bleu_score=0, #bleu_score(original_text, compressed_text),
            cosine_similarity=cosine_similarity(original_text, compressed_text),
            duration=duration,
            notes=notes,
        )


class CompressionExperiment(ABC):
    metadata: ExperimentMetadata

    @abstractmethod
    def load_source(self) -> str:
        """Load the text payload to analyze."""

    @abstractmethod
    def compress(self, text: str) -> str:
        """Apply the experiment's compression strategy."""

    def run(self, tokenizer: Encoding) -> CompressionResult:
        original_text = self.load_source()
        if not original_text:
            raise ValueError(f"{self.metadata.name} returned empty source text")

        start_time = time.perf_counter()
        compressed_text = self.compress(original_text)
        duration = time.perf_counter() - start_time

        if compressed_text is None:
            raise ValueError(f"{self.metadata.name} produced no compressed text")

        return CompressionResult.from_payloads(
            metadata=self.metadata,
            original_text=original_text,
            compressed_text=compressed_text,
            tokenizer=tokenizer,
            duration=duration,
        )


def _count_tokens(tokenizer: Encoding, text: str) -> int:
    return len(tokenizer.encode(text, disallowed_special=()))

