from __future__ import annotations

import re
from pathlib import Path

import tiktoken

from agent.models import FileSummaryRequest, FileSummaryResult


class FileTool:
    """Safe file operations plus summarization helpers for agents."""

    _SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        if not self.root_dir.exists():
            raise FileNotFoundError(f"File tool root does not exist: {self.root_dir}")
        if not self.root_dir.is_dir():
            raise NotADirectoryError(f"File tool root must be a directory: {self.root_dir}")
        self.tokenizer = tiktoken.get_encoding("cl100k_base")

    def _resolve_path(self, relative_path: str) -> Path:
        candidate = (self.root_dir / relative_path).resolve()
        if self.root_dir not in candidate.parents and candidate != self.root_dir:
            raise ValueError(f"Path {relative_path} escapes configured root {self.root_dir}")
        if not candidate.exists():
            raise FileNotFoundError(f"File not found: {candidate}")
        if not candidate.is_file():
            raise IsADirectoryError(f"Expected file but found directory: {candidate}")
        return candidate

    def _resolve_writable_path(self, relative_path: str) -> Path:
        candidate = (self.root_dir / relative_path).resolve()
        if self.root_dir not in candidate.parents and candidate != self.root_dir:
            raise ValueError(f"Path {relative_path} escapes configured root {self.root_dir}")
        if candidate.exists() and candidate.is_dir():
            raise IsADirectoryError(f"Expected file but found directory: {candidate}")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def read(self, relative_path: str) -> str:
        path = self._resolve_path(relative_path)
        return path.read_text(encoding="utf-8")

    def read_lines(
        self,
        relative_path: str,
        *,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> tuple[str, int, int | None, int | None]:
        text = self.read(relative_path)
        lines = text.splitlines()
        total_lines = len(lines)
        if total_lines == 0:
            return "", 0, None, None
        start = start_line or 1
        if start < 1 or start > total_lines:
            raise ValueError(f"start_line must be between 1 and {total_lines}")
        end = end_line or total_lines
        if end < start or end > total_lines:
            raise ValueError(f"end_line must be between {start} and {total_lines}")
        selected = "\n".join(lines[start - 1 : end])
        return selected, total_lines, start, end

    def search(
        self,
        relative_path: str,
        query: str,
        *,
        case_sensitive: bool = False,
    ) -> list[tuple[int, str]]:
        text = self.read(relative_path)
        lines = text.splitlines()
        matches: list[tuple[int, str]] = []
        needle = query if case_sensitive else query.lower()
        for idx, line in enumerate(lines, start=1):
            haystack = line if case_sensitive else line.lower()
            if needle in haystack:
                matches.append((idx, line))
        return matches

    def stats(self, relative_path: str) -> tuple[int, int, int]:
        path = self._resolve_path(relative_path)
        text = path.read_text(encoding="utf-8")
        return len(text.splitlines()), len(text), path.stat().st_size

    def write(self, relative_path: str, content: str, *, mode: str = "overwrite") -> int:
        path = self._resolve_writable_path(relative_path)
        if mode not in {"overwrite", "append"}:
            raise ValueError("mode must be 'overwrite' or 'append'")
        write_mode = "a" if mode == "append" else "w"
        with path.open(write_mode, encoding="utf-8") as stream:
            stream.write(content)
        return len(content.encode("utf-8"))

    def replace_text(self, relative_path: str, old: str, new: str) -> int:
        path = self._resolve_path(relative_path)
        text = path.read_text(encoding="utf-8")
        occurrences = text.count(old)
        if occurrences == 0:
            return 0
        path.write_text(text.replace(old, new), encoding="utf-8")
        return occurrences

    def insert_after_line(
        self,
        relative_path: str,
        *,
        line_number: int,
        content: str,
    ) -> int:
        if line_number < 0:
            raise ValueError("line_number must be non-negative")
        path = self._resolve_path(relative_path)
        raw_text = path.read_text(encoding="utf-8")
        lines = raw_text.splitlines()
        if line_number > len(lines):
            raise ValueError(f"line_number must be <= {len(lines)}")
        insert_index = line_number  # after the specified line number (1-based)
        lines.insert(insert_index, content)
        newline = "\n"
        trailing_newline = raw_text.endswith(newline)
        new_text = newline.join(lines)
        if trailing_newline:
            new_text += newline
        path.write_text(new_text, encoding="utf-8")
        return insert_index + 1

    def find_line(self, relative_path: str, query: str) -> int | None:
        matches = self.search(relative_path, query, case_sensitive=False)
        return matches[0][0] if matches else None

    def _limit_sentences(self, text: str, max_sentences: int) -> str:
        stripped = text.strip()
        if not stripped:
            return stripped
        sentences = self._SENTENCE_PATTERN.split(stripped)
        if len(sentences) <= max_sentences:
            return stripped
        return " ".join(sentences[:max_sentences]).strip()

    def build_summary(
        self,
        *,
        request: FileSummaryRequest,
        original_text: str,
        summary_text: str,
    ) -> FileSummaryResult:
        limited_summary = self._limit_sentences(summary_text, request.max_sentences)
        original_tokens = len(self.tokenizer.encode(original_text, disallowed_special=()))
        summary_tokens = len(self.tokenizer.encode(limited_summary, disallowed_special=()))
        compression_ratio = (
            summary_tokens / original_tokens if original_tokens > 0 else 1.0
        )
        return FileSummaryResult(
            relative_path=request.relative_path,
            original_tokens=original_tokens,
            summary_tokens=summary_tokens,
            compression_ratio=compression_ratio,
            summary=limited_summary,
        )

