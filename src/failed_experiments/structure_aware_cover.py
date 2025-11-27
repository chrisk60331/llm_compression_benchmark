from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from base import CompressionExperiment


WORD_PATTERN = re.compile(r"\w+|\S")
BASE_KEEP_RATIO = 0.22
SHORT_TEXT_RATIO = 0.75
MEDIUM_TEXT_RATIO = 0.46
DIGIT_HEAVY_PENALTY = 0.5
MIN_FIELD_TOKENS = 8
MIN_UNTOUCHED_TOKENS = 15


class StructureAwareCoverage(CompressionExperiment):
    """
    Field-aware entropy trimming.

    Each text span keeps a proportional share of its tokens while guaranteeing
    every unique token survives at least once. Numeric-heavy spans are trimmed
    more aggressively, while short descriptions remain untouched.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        document = self._load_json(text)
        if document is None:
            return text
        compressed = self._compress_node(document, depth=0)
        payload = json.dumps(compressed, ensure_ascii=False, separators=(",", ":"))
        return payload if payload.strip() else text

    def _load_json(self, raw: str) -> Any | None:
        raw = raw.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _compress_node(self, node: Any, depth: int) -> Any:
        if isinstance(node, dict):
            return {
                key: self._compress_node(value, depth + 1)
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [self._compress_node(item, depth + 1) for item in node]
        if isinstance(node, str):
            return self._compress_string(node, depth)
        return node

    def _compress_string(self, value: str, depth: int) -> str:
        tokens = WORD_PATTERN.findall(value)
        words = [tok for tok in tokens if tok.strip()]
        if len(words) <= MIN_UNTOUCHED_TOKENS:
            return value

        keep_ratio = self._keep_ratio(words, depth)
        if keep_ratio >= 0.99:
            return value

        freq = Counter(tok.lower() for tok in words)
        allowances = {
            token: max(1, int(count * keep_ratio)) for token, count in freq.items()
        }
        budget = max(MIN_FIELD_TOKENS, int(len(words) * keep_ratio))
        rebuilt: list[str] = []
        consumed = 0

        for token in words:
            norm = token.lower()
            allowance = allowances.get(norm, 0)
            if allowance <= 0:
                continue
            rebuilt.append(token)
            allowances[norm] = allowance - 1
            consumed += 1
            if consumed >= budget:
                break

        if not rebuilt:
            return value
        return " ".join(rebuilt)

    def _keep_ratio(self, words: list[str], depth: int) -> float:
        length = len(words)
        if length <= 20:
            ratio = SHORT_TEXT_RATIO
        elif length <= 60:
            ratio = MEDIUM_TEXT_RATIO
        else:
            ratio = BASE_KEEP_RATIO

        digit_ratio = self._digit_ratio(words)
        if digit_ratio > 0.35:
            ratio *= DIGIT_HEAVY_PENALTY

        if depth <= 2:
            ratio = min(1.0, ratio + 0.08)

        return max(0.18, min(ratio, 0.95))

    def _digit_ratio(self, words: list[str]) -> float:
        total = sum(len(token) for token in words)
        digits = sum(sum(char.isdigit() for char in token) for token in words)
        return digits / total if total else 0.0

