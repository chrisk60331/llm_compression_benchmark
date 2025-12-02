from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

from base import CompressionExperiment


TOKEN_PATTERN = re.compile(r"\w+|\S")
URL_PATTERN = re.compile(r"^https?://", re.IGNORECASE)
HASH_PATTERN = re.compile(r"^[0-9a-f]{32,}$", re.IGNORECASE)

ARRAY_KEEP_RATIO = 0.18
ARRAY_MIN_ITEMS = 30
ARRAY_MAX_ITEMS = 220
ARRAY_EDGE_RATIO = 0.12

FIELD_SAMPLE_TRIGGER = 120
FIELD_KEEP_RATIO = 0.45
FIELD_MIN = 40
FIELD_MAX = 440

MIN_TEXT_TOKENS = 80
LONG_TEXT_THRESHOLD = 500
TEXT_HEAD_TOKENS = 140
TEXT_TAIL_TOKENS = 140
TEXT_BODY_RATIO = 0.25
TEXT_BODY_MIN = 120


SKIP_FIELD_SUFFIXES = (
    "_url",
    "_small_url",
    "_thumb_url",
    "_debug",
    "_debug_tags",
)

SKIP_FIELD_NAMES = {
    "images",
    "selected_images",
}


class LongDocumentFocus(CompressionExperiment):
    """
    Hierarchical compression tuned for very long JSON payloads.

    - Down-samples oversized arrays while preserving head/middle/tail context
    - Scores and prunes large dictionaries when they exceed a safe field budget
    - Compresses long text spans by keeping leading/trailing context plus
      entropy-weighted mid sections
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        document = self._safe_load_json(text)
        if document is None:
            fallback = self._compress_plaintext(text)
            return fallback if fallback.strip() else text

        compressed = self._compress_node(document, depth=0)
        if compressed is None:
            return text
        try:
            payload = json.dumps(
                compressed, ensure_ascii=False, separators=(",", ":")
            )
        except (TypeError, ValueError):
            return text
        return payload if payload.strip() else text

    def _safe_load_json(self, raw: str) -> Any | None:
        snippet = raw.strip()
        if not snippet:
            return None
        if snippet[0] not in ("{", "["):
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _compress_node(self, node: Any, depth: int) -> Any | None:
        if isinstance(node, dict):
            return self._compress_dict(node, depth)
        if isinstance(node, list):
            return self._compress_list(node, depth)
        if isinstance(node, str):
            return self._compress_string(node, depth)
        return node

    def _compress_dict(self, node: dict[str, Any], depth: int) -> dict | None:
        if not node:
            return None

        items = list(node.items())
        if len(items) > FIELD_SAMPLE_TRIGGER:
            items = self._select_fields(items, depth)

        result: dict[str, Any] = {}
        for key, value in items:
            if self._should_skip_field(key):
                continue
            filtered = self._compress_node(value, depth + 1)
            if filtered is not None:
                result[key] = filtered
        return result if result else None

    def _select_fields(
        self, items: list[tuple[str, Any]], depth: int
    ) -> list[tuple[str, Any]]:
        budget = self._field_budget(len(items), depth)
        scored = sorted(
            items,
            key=lambda kv: (
                self._field_signal_score(kv[0], kv[1]),
                -len(kv[0]),
            ),
            reverse=True,
        )
        return scored[:budget]

    def _field_budget(self, total: int, depth: int) -> int:
        base_ratio = FIELD_KEEP_RATIO + (0.1 if depth <= 1 else 0.0)
        ratio = min(0.85, base_ratio)
        budget = max(FIELD_MIN, int(total * ratio))
        budget = min(budget, FIELD_MAX, total)
        return budget

    def _field_signal_score(self, key: str, value: Any) -> float:
        size_estimate = self._estimate_payload_size(value)
        depth_bonus = 1.2 if isinstance(value, (dict, list)) else 1.0
        numeric_penalty = 0.4 if isinstance(value, (int, float)) else 1.0
        return math.log1p(size_estimate) * depth_bonus * numeric_penalty

    def _estimate_payload_size(self, value: Any) -> int:
        if value is None:
            return 0
        if isinstance(value, str):
            return len(value)
        if isinstance(value, (int, float, bool)):
            return 1
        if isinstance(value, list):
            return len(value)
        if isinstance(value, dict):
            return len(value)
        return 1

    def _compress_list(self, node: list[Any], depth: int) -> list | None:
        if not node:
            return None

        items = self._sample_array(node)
        result = []
        for item in items:
            filtered = self._compress_node(item, depth + 1)
            if filtered is not None:
                result.append(filtered)
        return result if result else None

    def _sample_array(self, node: list[Any]) -> list[Any]:
        length = len(node)
        if length <= ARRAY_MIN_ITEMS:
            return node

        budget = min(
            ARRAY_MAX_ITEMS,
            max(ARRAY_MIN_ITEMS, int(length * ARRAY_KEEP_RATIO)),
        )

        indices: set[int] = set()
        edge = max(5, int(budget * ARRAY_EDGE_RATIO))
        indices.update(range(0, min(length, edge)))
        indices.update(range(max(length - edge, 0), length))

        mid_span = min(edge * 2, length)
        mid_start = max(0, (length - mid_span) // 2)
        indices.update(range(mid_start, min(length, mid_start + mid_span)))

        if len(indices) < budget:
            step = length / budget
            for i in range(budget):
                idx = min(length - 1, int(i * step))
                indices.add(idx)
                if len(indices) >= budget:
                    break

        if len(indices) < budget:
            scored = sorted(
                range(length),
                key=lambda idx: self._estimate_payload_size(node[idx]),
                reverse=True,
            )
            for idx in scored:
                indices.add(idx)
                if len(indices) >= budget:
                    break

        selected = sorted(indices)
        return [node[i] for i in selected]

    def _compress_string(self, value: str, depth: int) -> str | None:
        stripped = value.strip()
        if not stripped:
            return None
        if URL_PATTERN.match(stripped) or HASH_PATTERN.match(stripped):
            return None

        tokens = TOKEN_PATTERN.findall(value)
        if len(tokens) <= MIN_TEXT_TOKENS:
            return value

        if len(tokens) <= LONG_TEXT_THRESHOLD:
            return " ".join(self._entropy_trim(tokens))

        head = tokens[:TEXT_HEAD_TOKENS]
        tail = tokens[-TEXT_TAIL_TOKENS :]
        middle = tokens[TEXT_HEAD_TOKENS : max(TEXT_HEAD_TOKENS, len(tokens) - TEXT_TAIL_TOKENS)]
        body_budget = max(TEXT_BODY_MIN, int(len(tokens) * TEXT_BODY_RATIO))
        mid_tokens = self._entropy_trim(middle, budget=body_budget)
        return " ".join(head + mid_tokens + tail)

    def _entropy_trim(self, tokens: list[str], budget: int | None = None) -> list[str]:
        if budget is None:
            budget = max(TEXT_BODY_MIN // 2, int(len(tokens) * TEXT_BODY_RATIO))

        freq = Counter(tok.lower() for tok in tokens)
        seen: Counter[str] = Counter()
        scored: list[tuple[float, int, str]] = []

        for idx, tok in enumerate(tokens):
            norm = tok.lower()
            rarity = 1.0 / (1.0 + freq[norm])
            novelty = 1.0 / (1.0 + seen[norm])
            seen[norm] += 1
            position = idx / max(1, len(tokens) - 1)
            position_weight = 1.35 if 0.25 <= position <= 0.75 else 1.0
            score = rarity * novelty * position_weight
            scored.append((score, idx, tok))

        scored.sort(key=lambda item: -item[0])
        keep_indices = sorted(idx for _, idx, _ in scored[:budget])
        trimmed = [tokens[idx] for idx in keep_indices]
        return trimmed

    def _compress_plaintext(self, text: str) -> str:
        tokens = TOKEN_PATTERN.findall(text)
        if not tokens:
            return text
        head = tokens[:TEXT_HEAD_TOKENS]
        tail = tokens[-TEXT_TAIL_TOKENS :]
        middle = tokens[TEXT_HEAD_TOKENS : max(TEXT_HEAD_TOKENS, len(tokens) - TEXT_TAIL_TOKENS)]
        mid_tokens = self._entropy_trim(middle)
        return " ".join(head + mid_tokens + tail)

    def _should_skip_field(self, key: str) -> bool:
        if key in SKIP_FIELD_NAMES:
            return True
        return any(key.endswith(suffix) for suffix in SKIP_FIELD_SUFFIXES)

