from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import math
from typing import Any, Iterable

from pydantic import BaseModel, Field

from base import CompressionExperiment

TOKEN_PATTERN = re.compile(r"\w+|\S")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")
TARGET_RATIO = 0.32
MID_RATIO = 0.42
SHORT_RATIO = 0.4
MID_TOKEN_THRESHOLD = 25000
SHORT_TOKEN_THRESHOLD = 12000
MIN_TOKEN_BUDGET = 2400
MIN_SENTENCE_TOKENS = 6
MIN_FIELD_LENGTH = 12
NOVELTY_FLOOR = 0.15
MAX_AGGREGATE_ENTRIES = 5
MAX_AGGREGATE_CHARS = 600
MAX_SCALAR_VALUE_LENGTH = 48


class SpanStats(BaseModel):
    path: str
    depth: int
    text: str
    order: int
    tokens: tuple[str, ...] = Field(default_factory=tuple)


class SentenceCandidate(BaseModel):
    path: str
    depth: int
    sentence: str
    rendered: str
    tokens: tuple[str, ...]
    unique_tokens: tuple[str, ...]
    score: float
    order: int


class NoveltyPreservingCover(CompressionExperiment):
    """
    Preserves high-novelty spans by combining rarity-aware scoring with structural quotas.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        document = self._safe_load_json(text)
        if document is None:
            return text

        spans = list(self._flatten(document))
        if not spans:
            return text

        path_counts = Counter(span.path for span in spans)
        global_freq = self._build_frequency(spans)
        candidates = self._build_candidates(spans, global_freq, path_counts)
        if not candidates:
            return text

        baseline_tokens = len(self._tokenize(text))
        token_budget = self._token_budget(baseline_tokens)
        selected = self._select_sentences(candidates, token_budget)
        if not selected:
            return text

        return "\n".join(selected)

    def _safe_load_json(self, raw: str) -> Any | None:
        raw = raw.strip()
        if not raw:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None

    def _flatten(self, node: Any, path: str = "$", depth: int = 0, order: list[int] | None = None) -> Iterable[SpanStats]:
        if order is None:
            order = [0]
        if isinstance(node, dict):
            aggregate = self._aggregate_dict_text(node, depth)
            if aggregate:
                order[0] += 1
                tokens = self._tokenize(aggregate)
                yield SpanStats(
                    path=f"{path}.__aggregate__",
                    depth=depth,
                    text=aggregate,
                    order=order[0],
                    tokens=tuple(tokens),
                )
            for key, value in node.items():
                yield from self._flatten(value, f"{path}.{key}", depth + 1, order)
        elif isinstance(node, list):
            for index, item in enumerate(node):
                yield from self._flatten(item, f"{path}[{index}]", depth + 1, order)
        else:
            text = self._stringify(node)
            tokens = self._tokenize(text)
            if len(text.strip()) < MIN_FIELD_LENGTH:
                return
            order[0] += 1
            yield SpanStats(
                path=path,
                depth=depth,
                text=text,
                order=order[0],
                tokens=tuple(tokens),
            )

    def _build_frequency(self, spans: Iterable[SpanStats]) -> Counter[str]:
        freq: Counter[str] = Counter()
        for span in spans:
            freq.update(span.tokens)
        return freq

    def _build_candidates(self, spans: Iterable[SpanStats], freq: Counter[str], path_counts: Counter[str]) -> list[SentenceCandidate]:
        candidates: list[SentenceCandidate] = []
        for span in spans:
            if span.depth <= 1:
                sentences = [span.text]
            else:
                sentences = self._split_sentences(span.text)
            for offset, sentence in enumerate(sentences):
                tokens = tuple(self._tokenize(sentence))
                if len(tokens) < MIN_SENTENCE_TOKENS:
                    continue
                unique = tuple(sorted(set(tokens)))
                score = self._score_sentence(tokens, unique, span.depth, span.path, freq, path_counts[span.path])
                order_value = span.order * 1000 + offset
                rendered = self._render_sentence(sentence.strip(), span.depth, span.path)
                candidates.append(
                    SentenceCandidate(
                        path=span.path,
                        depth=span.depth,
                        sentence=sentence.strip(),
                        rendered=rendered,
                        tokens=tokens,
                        unique_tokens=unique,
                        score=score,
                        order=order_value,
                    )
                )
        return candidates

    def _score_sentence(
        self,
        tokens: tuple[str, ...],
        unique_tokens: tuple[str, ...],
        depth: int,
        path: str,
        freq: Counter[str],
        path_frequency: int,
    ) -> float:
        # Reward rare tokens and shallow structure while penalizing numeric-heavy spans.
        rarity = sum(1.0 / (1 + freq[token]) for token in unique_tokens)
        diversity = len(unique_tokens) / len(tokens)
        digit_penalty = 0.7 if self._digit_ratio(tokens) > 0.4 else 1.0
        depth_boost = 1.25 if depth <= 1 else 1.05 if depth <= 3 else 0.9
        path_density = 1 / max(1.0, math.log1p(path_frequency))
        path_boost = 1.0 + min(0.6, path_density)
        novelty_hint = sum(1 for token in unique_tokens if freq[token] <= 2) / max(len(unique_tokens), 1)
        return rarity * diversity * depth_boost * path_boost * digit_penalty * (1 + 0.4 * novelty_hint)

    def _select_sentences(self, candidates: list[SentenceCandidate], token_budget: int) -> list[str]:
        coverage: set[str] = set()
        per_path: defaultdict[str, int] = defaultdict(int)
        tokens_used = 0
        output: list[str] = []
        used_ids: set[int] = set()

        grouped: dict[str, list[SentenceCandidate]] = {}
        path_order: list[str] = []
        for candidate in sorted(candidates, key=lambda c: (c.order, -c.score)):
            if candidate.path not in grouped:
                grouped[candidate.path] = []
                path_order.append(candidate.path)
            grouped[candidate.path].append(candidate)

        def accept(candidate: SentenceCandidate, enforce_novelty: bool) -> bool:
            nonlocal tokens_used
            if tokens_used >= token_budget and output:
                return False
            quota = self._path_quota(candidate.depth)
            if per_path[candidate.path] >= quota:
                return False
            if enforce_novelty:
                # Enforce novelty gating so each kept sentence contributes new information.
                novelty_ratio = (
                    sum(1 for token in candidate.unique_tokens if token not in coverage)
                    / max(len(candidate.unique_tokens), 1)
                )
                if novelty_ratio < NOVELTY_FLOOR and per_path[candidate.path] > 0:
                    return False

            candidate_tokens = len(candidate.tokens)
            if tokens_used + candidate_tokens > token_budget and output:
                return False

            output.append(candidate.rendered)
            per_path[candidate.path] += 1
            coverage.update(candidate.unique_tokens)
            tokens_used += candidate_tokens
            used_ids.add(id(candidate))
            return True

        for path in path_order:
            for candidate in sorted(grouped.get(path, []), key=lambda c: (-c.score, c.order)):
                if accept(candidate, enforce_novelty=False):
                    break

        for candidate in sorted(candidates, key=lambda c: (-c.score, c.order)):
            if id(candidate) in used_ids:
                continue
            if tokens_used >= token_budget:
                break
            accept(candidate, enforce_novelty=True)

        return [sentence for sentence in output if sentence]

    def _path_quota(self, depth: int) -> int:
        if depth <= 1:
            return 4
        if depth <= 3:
            return 3
        return 2

    def _stringify(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (str, int, float)):
            return str(value)
        if isinstance(value, bool):
            return "true" if value else "false"
        return json.dumps(value, ensure_ascii=False)

    def _split_sentences(self, text: str) -> list[str]:
        if not text:
            return []
        parts = SENTENCE_PATTERN.split(text)
        if len(parts) == 1:
            return [text]
        return [part for part in parts if part.strip()]

    def _tokenize(self, text: str) -> list[str]:
        if not text:
            return []
        return [token.lower() for token in TOKEN_PATTERN.findall(text)]

    def _digit_ratio(self, tokens: Iterable[str]) -> float:
        total = sum(len(token) for token in tokens)
        if total == 0:
            return 0.0
        digits = sum(sum(char.isdigit() for char in token) for token in tokens)
        return digits / total

    def _token_budget(self, baseline_tokens: int) -> int:
        if baseline_tokens <= SHORT_TOKEN_THRESHOLD:
            ratio = SHORT_RATIO
        elif baseline_tokens <= MID_TOKEN_THRESHOLD:
            ratio = MID_RATIO
        else:
            ratio = TARGET_RATIO
        budget = int(baseline_tokens * ratio)
        return max(MIN_TOKEN_BUDGET, budget, 1)

    def _render_sentence(self, sentence: str, depth: int, path: str) -> str:
        label = self._path_label(path)
        if label and depth <= 3:
            return f"{label}: {sentence}"
        return sentence

    def _path_label(self, path: str) -> str:
        if not path:
            return ""
        segment = path.rsplit(".", 1)[-1]
        segment = segment.split("[", 1)[0]
        segment = segment.strip("$_:")
        return segment.replace("_", " ").strip()

    def _aggregate_dict_text(self, node: dict[str, Any], depth: int) -> str:
        if depth < 1:
            return ""
        string_items: list[str] = []
        total_chars = 0
        for key, value in node.items():
            label = self._format_label(key)
            if not label:
                continue
            if isinstance(value, str):
                cleaned = value.strip()
                if len(cleaned) < MIN_FIELD_LENGTH or len(cleaned) > MAX_AGGREGATE_CHARS:
                    continue
                token_count = len(self._tokenize(cleaned))
                if token_count < MIN_SENTENCE_TOKENS or token_count > 120:
                    continue
                entry = f"{label}: {cleaned}"
            elif isinstance(value, (int, float)):
                scalar = str(value)
                if len(scalar) > MAX_SCALAR_VALUE_LENGTH:
                    continue
                entry = f"{label}: {scalar}"
            else:
                continue

            string_items.append(entry)
            total_chars += len(entry)
            if len(string_items) >= MAX_AGGREGATE_ENTRIES or total_chars >= MAX_AGGREGATE_CHARS:
                break

        if len(string_items) >= 2:
            return " | ".join(string_items)
        return ""

    def _format_label(self, raw: str) -> str:
        cleaned = raw.replace("_", " ").strip(" .:$")
        return cleaned[:48].strip()

