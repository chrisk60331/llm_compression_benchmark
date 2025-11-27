from __future__ import annotations

import tiktoken

from base import CompressionExperiment
from experiments.hybrid_entropy_sampler import HybridEntropySampler
from experiments.semantic_field_filter import SemanticFieldFilter
from experiments.redundancy_aware import RedundancyAwareExperiment

LOWER_TOKEN_THRESHOLD = 20000
UPPER_TOKEN_THRESHOLD = 60000


class AutoSemanticHybrid(CompressionExperiment):
    """
    Composite experiment that delegates to HybridEntropySampler or SemanticFieldFilter
    based on input token count.
    
    - If original_tokens < 20000: uses HybridEntropySampler
    - If original_tokens >= 20000: uses SemanticFieldFilter
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        tokenizer = tiktoken.get_encoding("cl100k_base")
        original_tokens = len(tokenizer.encode(text, disallowed_special=()))

        if original_tokens < LOWER_TOKEN_THRESHOLD:
            delegate = HybridEntropySampler(self.metadata)
        elif original_tokens < UPPER_TOKEN_THRESHOLD:
            delegate = SemanticFieldFilter(self.metadata)
        else:
            delegate = RedundancyAwareExperiment(self.metadata)

        return delegate.compress(text)

