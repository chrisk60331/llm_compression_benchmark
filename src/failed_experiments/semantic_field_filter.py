from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from base import CompressionExperiment


# Generic skip patterns for field names
SKIP_FIELD_SUFFIXES = (
    "_url",
    "_small_url",
    "_thumb_url",
    "_debug",
    "_debug_tags",
)

# Fields to always skip (generic metadata)
SKIP_FIELD_NAMES = {
    "images",
    "selected_images",
}

# Low-signal value patterns
URL_PATTERN = re.compile(r"^https?://")
HASH_PATTERN = re.compile(r"^[0-9a-f]{24,}$", re.IGNORECASE)

TOKEN_PATTERN = re.compile(r"\w+|\S")

# Array sampling
ARRAY_SAMPLE_RATIO = 0.30
MIN_ARRAY_ITEMS = 15
MAX_ARRAY_ITEMS = 100

# Text compression
TEXT_KEEP_RATIO = 0.45
MIN_TOKENS_TO_COMPRESS = 40


class SemanticFieldFilter(CompressionExperiment):
    """
    Filters low-signal JSON content using content-based heuristics.
    
    Strategy:
    - Skip fields with metadata-like suffixes
    - Drop values that are URLs, hashes
    - Skip dictionaries that are predominantly numeric
    - Sample large arrays with stratified approach
    - Compress long text values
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

        # Sample arrays using stratified approach
        items_to_process = self._sample_array(node)

        filtered = []
        for item in items_to_process:
            filtered_item = self._filter_node(item, depth + 1)
            if filtered_item is not None:
                filtered.append(filtered_item)

        return filtered if filtered else None

    def _sample_array(self, node: list) -> list:
        length = len(node)

        if length <= MIN_ARRAY_ITEMS:
            return node

        sample_size = max(MIN_ARRAY_ITEMS, min(MAX_ARRAY_ITEMS, int(length * ARRAY_SAMPLE_RATIO)))
        step = length / sample_size
        indices = [int(i * step) for i in range(sample_size)]

        return [node[i] for i in indices]

    def _filter_string(self, value: str) -> str | None:
        stripped = value.strip()
        if not stripped:
            return None

        # Skip URLs and hashes
        if URL_PATTERN.match(stripped) or HASH_PATTERN.match(stripped):
            return None

        tokens = TOKEN_PATTERN.findall(value)
        if len(tokens) < MIN_TOKENS_TO_COMPRESS:
            return value

        return self._compress_text(tokens)

    def _compress_text(self, tokens: list[str]) -> str:
        freq = Counter(tok.lower() for tok in tokens)
        total = len(tokens)

        keep_count = max(10, int(total * TEXT_KEEP_RATIO))

        scored = []
        seen_counts: Counter[str] = Counter()
        for i, tok in enumerate(tokens):
            norm = tok.lower()
            token_freq = freq[norm]
            occurrence = seen_counts[norm]
            seen_counts[norm] += 1

            rarity = 1.0 / (1 + token_freq)
            position_weight = 1.4 if i < total * 0.1 else 1.0
            novelty = 1.0 if occurrence == 0 else 0.3 / (1 + occurrence)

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

