from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from base import CompressionExperiment


TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|\w+")
TARGET_KEEP_RATIO = 0.86
TOKEN_KEEP_RATIO = 0.78
NGRAM_SIZE = 4
PUNCT_CANDIDATES = {",", ";", ":", "(", ")", "[", "]"}
PUNCT_BUDGET_RATIO = 0.6
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "with",
}
LOW_SIGNAL_ALPHA_RATIO = 0.45
LOW_SIGNAL_MIN_LENGTH = 5
LOW_SIGNAL_BUDGET_RATIO = 0.4


class SalienceGuidedSampler(CompressionExperiment):
    """
    Token-level salience dropper that blends redundancy-aware scoring with
    lightweight lexical heuristics. It aims to shave ~10% of tokens while
    prioritizing high-entropy content.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        segments = TOKEN_PATTERN.findall(text)
        if not segments:
            return text

        token_infos, word_positions = self._tokenize(segments)
        total_tokens = sum(1 for info in token_infos if not info["is_space"])
        if total_tokens == 0:
            return text

        drop_budget = max(int(total_tokens * (1 - TARGET_KEEP_RATIO)), 1)
        word_tokens = [info for info in token_infos if info["is_word"]]
        if not word_tokens:
            return text

        freq = Counter(info["norm"] for info in word_tokens)
        entropy = self._entropy_scores(freq, len(word_tokens))
        redundancy = self._redundancy_map(word_positions)

        drop_candidates = self._build_candidates(token_infos, entropy, redundancy, freq)
        punct_indices = [
            info["idx"]
            for info in token_infos
            if info["is_punct"] and info["segment"] in PUNCT_CANDIDATES
        ]
        punct_budget = (
            int(len(punct_indices) * PUNCT_BUDGET_RATIO) if punct_indices else 0
        )
        low_signal_total = sum(
            1 for info in token_infos if info["is_word"] and info.get("low_signal")
        )
        low_signal_budget = (
            int(low_signal_total * LOW_SIGNAL_BUDGET_RATIO)
            if low_signal_total
            else 0
        )

        drops_per_token: defaultdict[str, int] = defaultdict(int)
        max_drops_per_token = {
            token: max(0, freq[token] - max(1, int(freq[token] * TOKEN_KEEP_RATIO)))
            for token in freq
        }

        dropped = 0
        punct_dropped = 0
        low_signal_dropped = 0
        for candidate in drop_candidates:
            if dropped >= drop_budget:
                break
            info = token_infos[candidate["idx"]]
            if info["is_word"]:
                norm = info["norm"]
                if freq[norm] <= 1:
                    if not info.get("low_signal"):
                        continue
                    if low_signal_dropped >= low_signal_budget:
                        continue
                    segments[info["idx"]] = ""
                    low_signal_dropped += 1
                    dropped += 1
                    continue
                if max_drops_per_token[norm] <= 0:
                    continue
                if drops_per_token[norm] >= max_drops_per_token[norm]:
                    continue
                segments[info["idx"]] = ""
                drops_per_token[norm] += 1
                dropped += 1
            elif info["is_punct"]:
                if info["segment"] not in PUNCT_CANDIDATES:
                    continue
                if punct_dropped >= punct_budget:
                    continue
                segments[info["idx"]] = ""
                punct_dropped += 1
                dropped += 1

        compressed = "".join(segments)
        return compressed if compressed.strip() else text

    def _tokenize(self, segments: list[str]) -> tuple[list[dict], list[tuple[int, dict]]]:
        token_infos: list[dict] = []
        word_positions: list[tuple[int, dict]] = []

        for idx, segment in enumerate(segments):
            is_space = segment.isspace()
            is_punct = bool(re.fullmatch(r"[^\w\s]", segment))
            is_word = bool(re.fullmatch(r"\w+", segment))
            norm = segment.lower() if is_word else segment
            alpha_ratio = (
                (sum(ch.isalpha() for ch in segment) / len(segment))
                if is_word and segment
                else 0.0
            )
            low_signal = (
                is_word
                and len(segment) >= LOW_SIGNAL_MIN_LENGTH
                and alpha_ratio < LOW_SIGNAL_ALPHA_RATIO
            )
            info = {
                "idx": idx,
                "segment": segment,
                "norm": norm,
                "is_space": is_space,
                "is_punct": is_punct,
                "is_word": is_word,
                "low_signal": low_signal,
            }
            if is_word:
                word_positions.append((idx, info))
            token_infos.append(info)

        return token_infos, word_positions

    def _entropy_scores(self, freq: Counter[str], total_words: int) -> dict[str, float]:
        if total_words == 0:
            return {}
        scores: dict[str, float] = {}
        for token, count in freq.items():
            probability = count / total_words
            scores[token] = -math.log2(probability)
        return scores

    def _redundancy_map(self, word_positions: list[tuple[int, dict]]) -> dict[int, int]:
        position_occurrence: dict[int, int] = defaultdict(lambda: 0)
        if len(word_positions) < NGRAM_SIZE:
            return position_occurrence

        ngram_positions: dict[tuple[str, ...], list[list[int]]] = defaultdict(list)
        for start in range(len(word_positions) - NGRAM_SIZE + 1):
            ngram = tuple(
                word_positions[j][1]["norm"] for j in range(start, start + NGRAM_SIZE)
            )
            indices = [word_positions[j][0] for j in range(start, start + NGRAM_SIZE)]
            ngram_positions[ngram].append(indices)

        for occurrences in ngram_positions.values():
            if len(occurrences) <= 1:
                continue
            for occurrence_idx, positions in enumerate(occurrences):
                for pos in positions:
                    position_occurrence[pos] = max(
                        position_occurrence[pos], occurrence_idx
                    )

        return position_occurrence

    def _build_candidates(
        self,
        token_infos: list[dict],
        entropy: dict[str, float],
        redundancy: dict[int, int],
        freq: Counter[str],
    ) -> list[dict]:
        candidates: list[dict] = []
        for info in token_infos:
            if info["is_word"]:
                norm = info["norm"]
                if freq[norm] <= 1 and not info.get("low_signal"):
                    continue
                entropy_score = entropy.get(norm, 0.0)
                redundancy_level = redundancy.get(info["idx"], 0)
                stopword_penalty = 0.6 if norm in STOPWORDS else 0.0
                score = entropy_score - redundancy_level * 0.5 - stopword_penalty
                candidates.append({"idx": info["idx"], "score": score})
            elif info["is_punct"] and info["segment"] in PUNCT_CANDIDATES:
                candidates.append({"idx": info["idx"], "score": -5.0})

        candidates.sort(key=lambda item: item["score"])
        return candidates

