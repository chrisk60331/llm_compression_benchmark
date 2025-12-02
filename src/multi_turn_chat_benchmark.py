from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Any

from tabulate import tabulate

from agent.compressed_agent import CompressedAgent
from agent.models import FileSummaryRequest
from agent.strands_file_agent import StrandsFileAgent
from agent.tools import FileTool
from metrics import token_f1, cosine_similarity

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def iter_data_files() -> list[Path]:
    return sorted(p for p in DATA_DIR.iterdir() if p.is_file())


def benchmark_data_files(max_sentences: int = 5) -> list[dict[str, Any]]:
    file_tool = FileTool(DATA_DIR)
    compressed_agent = CompressedAgent(file_tool=file_tool)
    strands_agent = StrandsFileAgent(DATA_DIR)

    results: list[dict[str, Any]] = []

    for data_file in iter_data_files():
        request = FileSummaryRequest(relative_path=data_file.name, max_sentences=max_sentences)
        record: dict[str, Any] = {
            "file": data_file.name,
            "relative_path": request.relative_path,
        }

        try:
            start = time.perf_counter()
            compressed_summary = compressed_agent.summarize_file(request)
            record["compressed_summary"] = compressed_summary.summary
            record["compressed_original_tokens"] = compressed_summary.original_tokens
            record["compressed_summary_tokens"] = compressed_summary.summary_tokens
            record["compressed_ratio"] = compressed_summary.compression_ratio
            record["compressed_duration"] = time.perf_counter() - start
        except Exception as exc:
            print(f"Compressed agent failed for {data_file.name}: {exc}", file=sys.stderr)
            traceback.print_exc()
            record["compressed_summary"] = ""
            record["compressed_original_tokens"] = 0
            record["compressed_summary_tokens"] = 0
            record["compressed_ratio"] = 0.0
            record["compressed_duration"] = 0.0

        try:
            start = time.perf_counter()
            strands_summary = strands_agent.summarize_file(request)
            record["strands_summary"] = strands_summary.summary
            record["original_tokens"] = strands_summary.original_tokens
            record["strands_summary_tokens"] = strands_summary.summary_tokens
            record["strands_ratio"] = strands_summary.compression_ratio
            record["strands_duration"] = time.perf_counter() - start
        except Exception as exc:
            print(f"Strands agent failed for {data_file.name}: {exc}", file=sys.stderr)
            traceback.print_exc()
            record["strands_summary"] = ""
            record["original_tokens"] = record.get("compressed_original_tokens", 0)
            record["strands_summary_tokens"] = 0
            record["strands_ratio"] = 0.0
            record["strands_duration"] = 0.0

        record["tokens_saved"] = max(
            record.get("original_tokens", 0) - record.get("strands_summary_tokens", 0), 0
        )
        record["tokens_delta_vs_compressed"] = (
            record.get("compressed_summary_tokens", 0) - record.get("strands_summary_tokens", 0)
        )

        record["token_f1"] = token_f1(
            record.get("compressed_summary", ""),
            record.get("strands_summary", ""),
        )
        record["cosine_similarity"] = cosine_similarity(
            record.get("compressed_summary", ""),
            record.get("strands_summary", ""),
        )

        results.append(record)

    return results


def print_results_table(results: list[dict[str, Any]]) -> None:
    table = [
        (
            r["file"],
            r.get("original_tokens", r.get("compressed_original_tokens", 0)),
            r.get("compressed_summary_tokens", 0),
            r.get("strands_summary_tokens", 0),
            r.get("tokens_saved", 0),
            f"{r.get('strands_ratio', 0):.4f}",
            f"{r.get('token_f1', 0):.4f}",
            f"{r.get('cosine_similarity', 0):.4f}",
            f"{r.get('compressed_duration', 0):.4f}",
            f"{r.get('strands_duration', 0):.4f}",
        )
        for r in results
    ]

    headers = (
        "file",
        "original_tokens",
        "compressed_summary_tokens",
        "strands_summary_tokens",
        "tokens_saved",
        "compression_ratio (strands)",
        "token_f1",
        "cosine_similarity",
        "compressed_duration (s)",
        "strands_duration (s)",
    )

    print(tabulate(table, headers=headers, tablefmt="github", disable_numparse=True))


def main() -> None:
    results = benchmark_data_files()
    print_results_table(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(exc, file=sys.stderr)
        traceback.print_exc()
        sys.exit(f"Benchmark failed: {exc}")

