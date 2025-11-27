from __future__ import annotations

import importlib
import inspect
import pkgutil
import sys
from typing import Iterable
from pathlib import Path
import traceback
import time 
import tiktoken
from tabulate import tabulate

from constants import EXPERIMENTS_PATH
from base import CompressionExperiment, CompressionResult, ExperimentMetadata

SKIP_MODULES = {"__init__", "__pycache__"}
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EXPERIMENT = sys.argv[1]


def discover_experiments() -> list[CompressionExperiment]:
    experiments: list[CompressionExperiment] = []
    for module_info in pkgutil.iter_modules([str(EXPERIMENTS_PATH)]):
        module_name = module_info.name
        if module_name in SKIP_MODULES or module_name.startswith("_"):
            continue
        module = importlib.import_module(f"experiments.{module_name}")
        experiment_metadata = ExperimentMetadata(
            name=module_name,
            description="",
            source_path=DATA_DIR / EXPERIMENT,
        )
        for _, obj in inspect.getmembers(module, inspect.isclass):
            if obj.__module__ != f"experiments.{module_name}":
                continue
            if not issubclass(obj, CompressionExperiment) or obj is CompressionExperiment:
                continue
            experiment_metadata.description = ""
            experiments.append(obj(experiment_metadata))

    experiments.sort(key=lambda exp: exp.metadata.name)
    return experiments


def run_benchmark(experiments: Iterable[CompressionExperiment]) -> list[CompressionResult]:
    tokenizer = tiktoken.get_encoding("cl100k_base")
    results: list[CompressionResult] = []
    for experiment in experiments:
        start = time.time()
        result = experiment.run(tokenizer)
        end = time.time()
        duration = end-start
        result.duration = duration
        results.append(result)
    return results


def print_table(results: list[CompressionResult]) -> None:
    table = [
        (
            result.metadata.name,
            result.original_tokens,
            result.compressed_tokens,
            round(result.compression_ratio, 4),
            round(result.token_f1, 4),
            # round(result.bleu_score, 4),
            # round(result.cosine_similarity, 4),
            round(result.duration, 4),
        )
        for result in results
    ]
    table = sorted(table, key=lambda x: x[4], reverse=True)
    headers = (
        "experiment",
        "baseline_tokens",
        "compressed_tokens",
        "compression_ratio",
        "token_f1",
        # "bleu",
        # "cosine",
        "duration (s)",
    )
    print(tabulate(table, headers=headers, tablefmt="github"))


def main() -> None:
    experiments = discover_experiments()
    if not experiments:
        raise SystemExit("No compression experiments found.")
    results = run_benchmark(experiments)
    print_table(results)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(exc)
        traceback.print_exc()
        sys.exit(f"Benchmark failed: {exc}")

