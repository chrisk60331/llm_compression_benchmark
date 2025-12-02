from __future__ import annotations

from collections.abc import Iterable

from base import CompressionExperiment, ExperimentMetadata

MIN_CHAR_BUDGET = 24_000
MAX_CHAR_BUDGET = 360_000
TARGET_RATIO = 0.38
HEAD_RATIO = 0.12
TAIL_RATIO = 0.12
MIN_HEAD_CHARS = 2_048
MIN_TAIL_CHARS = 2_048
WINDOW_COUNT = 6
MIN_WINDOW_SIZE = 1_024


class StreamWindowSampler(CompressionExperiment):
    """
    Budget-driven sampler that keeps head/tail plus evenly spaced middle windows.

    Designed to run close to control time by relying solely on deterministic
    string slicing—no tokenization, parsing, or global scans of the document.
    """

    def __init__(self, metadata: ExperimentMetadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        budget = self._compute_budget(len(text))
        if len(text) <= budget:
            return text

        head_budget = max(int(budget * HEAD_RATIO), MIN_HEAD_CHARS)
        tail_budget = max(int(budget * TAIL_RATIO), MIN_TAIL_CHARS)
        middle_budget = budget - head_budget - tail_budget

        window_count = WINDOW_COUNT
        window_size = 0
        if middle_budget <= 0:
            window_count = 0
            middle_budget = 0
        else:
            window_size = max(middle_budget // max(window_count, 1), MIN_WINDOW_SIZE)

        spans = [
            self._bounded_span(0, head_budget, len(text)),
            *self._middle_spans(len(text), head_budget, tail_budget, window_count, window_size),
            self._bounded_span(len(text) - tail_budget, tail_budget, len(text)),
        ]

        merged_spans = self._merge_overlaps(spans)
        pieces = [self._slice(text, start, end) for start, end in merged_spans]
        filtered = [snippet for snippet in pieces if snippet]

        return "\n\n".join(filtered) if filtered else text

    def _middle_spans(
        self,
        doc_len: int,
        head_budget: int,
        tail_budget: int,
        window_count: int,
        window_size: int,
    ) -> list[tuple[int, int]]:
        if window_count <= 0 or window_size <= 0:
            return []

        inner_start = head_budget
        inner_end = max(doc_len - tail_budget, inner_start)
        span = inner_end - inner_start
        if span <= 0:
            return []

        stride = span / (window_count + 1)
        half = window_size // 2
        spans: list[tuple[int, int]] = []
        for i in range(1, window_count + 1):
            center = int(inner_start + stride * i)
            start = center - half
            spans.append(self._bounded_span(start, window_size, doc_len))
        return spans

    def _compute_budget(self, doc_len: int) -> int:
        target = int(doc_len * TARGET_RATIO)
        budget = max(MIN_CHAR_BUDGET, target)
        budget = min(budget, MAX_CHAR_BUDGET)
        return min(budget, doc_len)

    def _bounded_span(self, start: int, length: int, doc_len: int) -> tuple[int, int]:
        bounded_start = max(start, 0)
        bounded_end = min(bounded_start + length, doc_len)
        return bounded_start, bounded_end

    def _merge_overlaps(self, spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        ordered = sorted(spans, key=lambda span: span[0])
        merged: list[tuple[int, int]] = []
        for span in ordered:
            if not merged:
                merged.append(span)
                continue
            last_start, last_end = merged[-1]
            start, end = span
            if start <= last_end:
                merged[-1] = (last_start, max(last_end, end))
            else:
                merged.append((start, end))
        return merged

    def _slice(self, text: str, start: int, end: int) -> str:
        snapped_start = self._snap_left(text, start)
        snapped_end = self._snap_right(text, end)
        if snapped_start >= snapped_end:
            return ""
        return text[snapped_start:snapped_end].strip()

    def _snap_left(self, text: str, index: int) -> int:
        index = max(index, 0)
        while index > 0 and not text[index - 1].isspace():
            index -= 1
        return index

    def _snap_right(self, text: str, index: int) -> int:
        n = len(text)
        index = min(max(index, 0), n)
        while index < n and not text[index].isspace():
            index += 1
        return index

