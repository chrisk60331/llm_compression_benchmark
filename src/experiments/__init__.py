"""Experiments package. Each module exposes at least one CompressionExperiment."""

__all__: list[str] = []
"""Experiment package for token compression benchmarks."""

from pathlib import Path

EXPERIMENTS_PATH = Path(__file__).resolve().parent
__all__: list[str] = []


