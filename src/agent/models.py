from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class FileSummaryRequest(BaseModel):
    relative_path: str
    max_sentences: int = Field(default=5, ge=1, description="Maximum sentences to retain in summary output.")


class FileSummaryResult(BaseModel):
    relative_path: str
    original_tokens: int
    summary_tokens: int
    compression_ratio: float
    summary: str


class FileReadResult(BaseModel):
    relative_path: str
    content: str
    line_start: int | None = None
    line_end: int | None = None
    total_lines: int


class FileSearchMatch(BaseModel):
    line_number: int
    line: str


class FileSearchResult(BaseModel):
    relative_path: str
    query: str
    matches: list[FileSearchMatch]


class FileWriteResult(BaseModel):
    relative_path: str
    mode: Literal["overwrite", "append"]
    bytes_written: int


class FileStatsResult(BaseModel):
    relative_path: str
    line_count: int
    character_count: int
    byte_count: int


class FileReplaceResult(BaseModel):
    relative_path: str
    replacements: int


class FileInsertResult(BaseModel):
    relative_path: str
    line_number: int
    inserted_text: str


class FileFindResult(BaseModel):
    relative_path: str
    query: str
    line_number: int | None

