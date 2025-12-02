from __future__ import annotations

import json
import os

import tiktoken

from base import CompressionExperiment
from successful_experiments.redundancy_aware_fast import FastRedundancyAwareExperiment
from successful_experiments.hybrid_entropy_sampler import HybridEntropySampler
from successful_experiments.stream_window_sampler import StreamWindowSampler

SMALL_THRESHOLD = 20_000
MEDIUM_THRESHOLD = 60_000
LARGE_THRESHOLD = 150_000
FAST_ENGINE_ENV = "AUTO_SEMANTIC_FAST_REDUNDANCY"


class AutoSemanticHybrid(CompressionExperiment):
    """
    Composite experiment that routes JSON documents to semantic filters and
    free-form text to redundancy-aware compression.

    - JSON inputs < 20000 tokens: HybridEntropySampler
    - JSON inputs between [20000, 60000): LongDocumentFocus
    - JSON inputs >= 60000 tokens OR any non-JSON text: redundancy-aware
      compression (fast variant preferred)
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

        self.hybrid = HybridEntropySampler(metadata)
        self.fast_redundancy = FastRedundancyAwareExperiment(metadata)
        self.stream = StreamWindowSampler(metadata)


    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        if not text.strip():
            return text

        token_count = len(text) / 3.5
        print(token_count)

        if token_count < SMALL_THRESHOLD:
            return self.hybrid.compress(text)

        if token_count < MEDIUM_THRESHOLD:
            return self.fast_redundancy.compress(text)

        if token_count < LARGE_THRESHOLD:
            return self.fast_redundancy.compress(text)

        return self.stream.compress(text)