from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from base import CompressionExperiment


SKIP_FIELD_SUFFIXES = (
    "_url",
    "_thumb_url",
    "_small_url",
    "_debug",
    "_debug_tags",
)

SKIP_FIELD_NAMES = {
    "images",
    "selected_images",
}

URL_PATTERN = re.compile(r"^https?://")
HASH_PATTERN = re.compile(r"^[0-9a-f]{24,}$", re.IGNORECASE)
TOKEN_PATTERN = re.compile(r"\w+|\S")

ARRAY_KEEP_RATIO = 0.40
MIN_ARRAY_ITEMS = 18
MAX_ARRAY_ITEMS = 250

TEXT_KEEP_RATIO = 0.62
MIN_TEXT_TOKENS = 45


class HybridEntropySampler(CompressionExperiment):
    """
    Hybrid compression that targets a better Pareto frontier than existing experiments.
    
    Strategy:
    - Field filtering: Skip metadata-like fields and URL/hash values
    - Array sampling: Stratified sampling with moderate retention
    - Text compression: Entropy-weighted selection preserving document start
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        document = self._safe_load_json(text)
        if document is None:
            return text

        filtered = self._filter_node(document, depth=0)
        if filtered is None:
            return text

        result = json.dumps(filtered, ensure_ascii=False, separators=(",", ":"))
        return result if result.strip() else text

    def _safe_load_json(self, raw: str) -> Any | None:
        raw = raw.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _filter_node(self, node: Any, depth: int) -> Any | None:
        if isinstance(node, dict):
            return self._filter_dict(node, depth)
        if isinstance(node, list):
            return self._filter_list(node, depth)
        if isinstance(node, str):
            return self._filter_string(node)
        return node

    def _filter_dict(self, node: dict, depth: int) -> dict | None:
        result = {}
        for key, value in node.items():
            if self._should_skip_field(key):
                continue
            filtered_value = self._filter_node(value, depth + 1)
            if filtered_value is not None:
                result[key] = filtered_value
        return result if result else None

    def _filter_list(self, node: list, depth: int) -> list | None:
        if not node:
            return None

        sampled = self._sample_array(node)

        filtered = []
        for item in sampled:
            filtered_item = self._filter_node(item, depth + 1)
            if filtered_item is not None:
                filtered.append(filtered_item)

        return filtered if filtered else None

    def _sample_array(self, node: list) -> list:
        length = len(node)

        if length <= MIN_ARRAY_ITEMS:
            return node

        sample_size = max(MIN_ARRAY_ITEMS, min(MAX_ARRAY_ITEMS, int(length * ARRAY_KEEP_RATIO)))
        step = length / sample_size
        indices = [int(i * step) for i in range(sample_size)]

        return [node[i] for i in indices]

    def _filter_string(self, value: str) -> str | None:
        stripped = value.strip()
        if not stripped:
            return None

        if URL_PATTERN.match(stripped) or HASH_PATTERN.match(stripped):
            return None

        tokens = TOKEN_PATTERN.findall(value)
        if len(tokens) < MIN_TEXT_TOKENS:
            return value

        return self._compress_text(tokens)

    def _compress_text(self, tokens: list[str]) -> str:
        freq = Counter(tok.lower() for tok in tokens)
        total = len(tokens)

        keep_count = max(15, int(total * TEXT_KEEP_RATIO))

        scored: list[tuple[float, int, str]] = []
        seen_counts: Counter[str] = Counter()

        for i, tok in enumerate(tokens):
            norm = tok.lower()
            token_freq = freq[norm]
            occurrence = seen_counts[norm]
            seen_counts[norm] += 1

            rarity = 1.0 / (1 + token_freq)

            position_frac = i / total
            if position_frac < 0.15:
                position_weight = 1.8
            elif position_frac < 0.4:
                position_weight = 1.2
            else:
                position_weight = 1.0

            novelty = 1.2 if occurrence == 0 else 0.6 / (1 + occurrence)

            score = rarity * position_weight * novelty
            scored.append((score, i, tok))

        scored.sort(key=lambda x: -x[0])
        keep_indices = sorted(idx for _, idx, _ in scored[:keep_count])

        result = [tokens[i] for i in keep_indices]
        return " ".join(result)

    def _should_skip_field(self, key: str) -> bool:
        if key in SKIP_FIELD_NAMES:
            return True
        for suffix in SKIP_FIELD_SUFFIXES:
            if key.endswith(suffix):
                return True
        return False
