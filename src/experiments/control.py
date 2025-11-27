from __future__ import annotations

from base import CompressionExperiment


class BaselineExperiment(CompressionExperiment):
    """Return the unmodified file contents as a comparison point."""

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        if text is None:
            raise ValueError("Baseline experiment requires source text")
        return text

