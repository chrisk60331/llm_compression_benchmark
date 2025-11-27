from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from typing import Any
import time
import logging

import boto3
import tiktoken
from tabulate import tabulate

from benchmark import discover_experiments
from metrics import token_f1

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"


logger = logging.getLogger(__name__)
logger.setLevel(logging.ERROR)


def summarize_with_bedrock(text: str, model_id: str = MODEL_ID) -> str:
    """Summarize text using AWS Bedrock LLM."""
    bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-west-2")
    
    prompt = f"""Please provide a concise summary of the following text:

{text}

Summary:"""
    
    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1000,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ]
    })
    
    response = bedrock_runtime.invoke_model(
        modelId=model_id,
        body=body
    )
    
    response_body = json.loads(response["body"].read())
    return response_body["content"][0]["text"].strip()


def get_reference_summary(source_path: Path) -> str:
    """Get reference summary from corresponding .txt file in data/."""
    txt_path = source_path.parent / f"{source_path.stem}.txt"
    if not txt_path.exists():
        raise FileNotFoundError(f"Reference summary not found: {txt_path}")
    return txt_path.read_text(encoding="utf-8")


def run_summarize_benchmark() -> list[dict[str, Any]]:
    """Run experiments, summarize compressed output, and compare with reference."""
    experiments = discover_experiments()
    if not experiments:
        raise SystemExit("No compression experiments found.")
    
    tokenizer = tiktoken.get_encoding("cl100k_base")
    results = []
    
    for experiment in experiments:
        try:
            start = time.time()

            result = experiment.run(tokenizer)
            end = time.time()
            result.duration = end - start

            compressed_text = experiment.compress(experiment.load_source())
            
            llm_summary = summarize_with_bedrock(compressed_text)
            logger.warning(f"{experiment.metadata.name}: {llm_summary}")
            reference_summary = get_reference_summary(experiment.metadata.source_path)
            
            f1_score = token_f1(reference_summary, llm_summary)
            
            results.append({
                "file": experiment.metadata.source_path,
                "experiment": experiment.metadata.name,
                "original_tokens": result.original_tokens,
                "compressed_tokens": result.compressed_tokens,
                "llm_summary_tokens": len(tokenizer.encode(llm_summary, disallowed_special=())),
                "reference_summary_tokens": len(tokenizer.encode(reference_summary, disallowed_special=())),
                "f1_score": f1_score,
                "compression_ratio": result.compression_ratio, 
                "duration": result.duration,
            })
        except Exception as exc:
            print(f"Error processing {experiment.metadata.name}: {exc}", file=sys.stderr)
            traceback.print_exc()
            results.append({
                "experiment": experiment.metadata.name,
                "compressed_tokens": 0,
                "llm_summary_tokens": 0,
                "reference_summary_tokens": 0,
                "f1_score": 0.0,
                "compression_ratio": 0.0, 
                "duration": 0.0,
            })
    
    return results


def print_summary_table(results: list[dict[str, Any]]) -> None:
    """Print summary statistics table."""
    table = [
        (
            r["file"],
            r["experiment"],
            r["original_tokens"],
            r["compressed_tokens"],
            # r["llm_summary_tokens"],
            # r["reference_summary_tokens"],
            round(r["compression_ratio"], 4),
            round(r["f1_score"], 4),
            round(r["duration"], 4),
            f"{(round(r["f1_score"], 4)/r["compressed_tokens"]):.8f}",
        )
        for r in results
    ]
    table = sorted(table, key=lambda x: x[7], reverse=True)
    headers = (
        "file",
        "experiment",
        "original_tokens",
        "compressed_tokens",
        # "llm_summary_tokens",
        # "reference_summary_tokens",
        "compression_ratio",
        "f1_score",
        "duration (s)",
        "token/f1",
    )
    print(tabulate(table, headers=headers, tablefmt="github", disable_numparse=True,))


def main() -> None:
    results = run_summarize_benchmark()
    print_summary_table(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(exc, file=sys.stderr)
        traceback.print_exc()
        sys.exit(f"Summarize benchmark failed: {exc}")

