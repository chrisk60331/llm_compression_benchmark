from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from base import CompressionExperiment, ExperimentMetadata


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
MAX_DROP_RATIO = 0.15
TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|\w+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}
LOW_INFO_LENGTH = 3
PUNCT_CANDIDATES = {",", ":", ";", "(", ")", "[", "]"}


class AdaptiveTokenDropExperiment(CompressionExperiment):
    """Drop globally frequent low-information tokens while preserving order."""

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        segments = TOKEN_PATTERN.findall(text)
        token_infos: list[dict[str, object]] = []
        frequencies: Counter[str] = Counter()

        for index, segment in enumerate(segments):
            if segment.isspace():
                continue
            is_punctuation = bool(re.fullmatch(r"[^\w\s]", segment))
            is_word = bool(re.fullmatch(r"\w+", segment))
            norm = segment.lower() if is_word else segment
            key = norm
            frequencies[key] += 1
            token_infos.append(
                {
                    "segment_index": index,
                    "segment": segment,
                    "key": key,
                    "is_word": is_word,
                    "is_punctuation": is_punctuation,
                }
            )

        total_tokens = len(token_infos)
        if total_tokens == 0:
            return text

        max_drop = int(total_tokens * MAX_DROP_RATIO)
        if max_drop == 0:
            return text

        drop_candidates: list[tuple[float, dict[str, object]]] = []
        for info in token_infos:
            segment = info["segment"]  # type: ignore[assignment]
            key = info["key"]  # type: ignore[assignment]
            freq_ratio = frequencies[key] / total_tokens
            if info["is_punctuation"] and segment in PUNCT_CANDIDATES:
                priority = 2.0 + freq_ratio
                drop_candidates.append((priority, info))
            elif info["is_word"]:
                word = segment.lower()
                if word in STOPWORDS:
                    priority = 1.8 + freq_ratio
                    drop_candidates.append((priority, info))
                elif (
                    len(word) <= LOW_INFO_LENGTH
                    and word.isalpha()
                    and freq_ratio >= 0.01
                ):
                    priority = 1.2 + freq_ratio
                    drop_candidates.append((priority, info))

        if not drop_candidates:
            return text

        drop_candidates.sort(
            key=lambda item: (-item[0], item[1]["segment_index"])  # type: ignore[index]
        )

        dropped = 0
        drops_per_key: defaultdict[str, int] = defaultdict(int)

        for _, info in drop_candidates:
            if dropped >= max_drop:
                break
            key = info["key"]  # type: ignore[assignment]
            total_for_key = frequencies[key]
            keep_limit = max(total_for_key - 1, 0)
            ratio_limit = 0.7 if info["is_punctuation"] else 0.4
            max_for_key = min(int(total_for_key * ratio_limit), keep_limit)
            if max_for_key <= 0:
                continue
            if drops_per_key[key] >= max_for_key:
                continue

            segment_index = info["segment_index"]  # type: ignore[assignment]
            segments[segment_index] = ""
            drops_per_key[key] += 1
            dropped += 1

        if dropped == 0:
            return text

        return "".join(segments)

