from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from base import CompressionExperiment, ExperimentMetadata


TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|\w+")
SENTENCE_END_PATTERN = re.compile(r"[.!?]\s*")


class InformationTheoreticExperiment(CompressionExperiment):
    """
    Uses information theory (entropy, mutual information) to select tokens
    that maximize information content while preserving semantic similarity.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def _tokenize_with_positions(self, text: str) -> list[dict[str, object]]:
        """Tokenize text and preserve position information."""
        segments = TOKEN_PATTERN.findall(text)
        tokens = []
        for index, segment in enumerate(segments):
            if segment.isspace():
                tokens.append({
                    "index": index,
                    "text": segment,
                    "normalized": segment,
                    "is_word": False,
                    "is_punctuation": False,
                    "is_space": True,
                })
            else:
                is_punctuation = bool(re.fullmatch(r"[^\w\s]", segment))
                is_word = bool(re.fullmatch(r"\w+", segment))
                normalized = segment.lower() if is_word else segment
                tokens.append({
                    "index": index,
                    "text": segment,
                    "normalized": normalized,
                    "is_word": is_word,
                    "is_punctuation": is_punctuation,
                    "is_space": False,
                })
        return tokens

    def _calculate_self_information(self, frequencies: Counter[str], total: int) -> dict[str, float]:
        """Calculate self-information I(x) = -log2(P(x)) for each token."""
        self_info = {}
        for token, freq in frequencies.items():
            prob = freq / total if total > 0 else 0.0
            if prob > 0:
                self_info[token] = -math.log2(prob)
            else:
                self_info[token] = 0.0
        return self_info

    def _segment_document(self, text: str) -> list[str]:
        """Split document into segments (sentences) for mutual information calculation."""
        sentences = SENTENCE_END_PATTERN.split(text)
        segments = [s.strip() for s in sentences if s.strip()]
        if not segments:
            segments = [text]
        return segments

    def _calculate_mutual_information(
        self,
        tokens: list[dict[str, object]],
        segments: list[str],
        token_frequencies: Counter[str],
    ) -> dict[str, float]:
        """Calculate mutual information between tokens and document segments."""
        total_tokens = len([t for t in tokens if t["is_word"]])
        if total_tokens == 0:
            return {}

        segment_token_counts: list[Counter[str]] = []
        for segment in segments:
            seg_tokens = re.findall(r"\w+", segment.lower())
            segment_token_counts.append(Counter(seg_tokens))

        total_segments = len(segments)
        if total_segments == 0:
            return {}

        mutual_info: dict[str, float] = {}
        for token, global_freq in token_frequencies.items():
            if not token or not token.isalnum():
                continue

            p_token = global_freq / total_tokens if total_tokens > 0 else 0.0
            if p_token == 0:
                mutual_info[token] = 0.0
                continue

            mi_sum = 0.0
            for seg_counter in segment_token_counts:
                seg_total = sum(seg_counter.values())
                if seg_total == 0:
                    continue

                p_seg = 1.0 / total_segments
                p_token_given_seg = seg_counter[token] / seg_total if seg_total > 0 else 0.0

                if p_token_given_seg > 0:
                    mi_contribution = p_seg * p_token_given_seg * math.log2(
                        p_token_given_seg / p_token + 1e-10
                    )
                    mi_sum += mi_contribution

            mutual_info[token] = max(0.0, mi_sum)

        return mutual_info

    def _score_tokens(
        self,
        tokens: list[dict[str, object]],
        self_info: dict[str, float],
        mutual_info: dict[str, float],
        selected_coverage: Counter[str],
    ) -> list[tuple[float, dict[str, object]]]:
        """Score tokens based on information content and redundancy."""
        scores = []
        total_selected = sum(selected_coverage.values())

        for token_info in tokens:
            if not token_info["is_word"]:
                continue

            normalized = token_info["normalized"]
            self_i = self_info.get(normalized, 0.0)
            mi = mutual_info.get(normalized, 0.0)

            redundancy_factor = 0.0
            if total_selected > 0:
                redundancy_factor = selected_coverage[normalized] / total_selected

            information_score = self_i * (1.0 + mi)
            redundancy_penalty = 1.0 - (redundancy_factor * 0.5)
            final_score = information_score * redundancy_penalty

            scores.append((final_score, token_info))

        return scores

    def _identify_sentence_boundaries(self, tokens: list[dict[str, object]]) -> set[int]:
        """Identify tokens that are sentence boundaries (punctuation + following space)."""
        boundaries = set()
        for i, token_info in enumerate(tokens):
            if token_info["is_punctuation"] and token_info["text"] in ".!?":
                boundaries.add(i)
                if i + 1 < len(tokens) and tokens[i + 1]["is_space"]:
                    boundaries.add(i + 1)
        return boundaries

    def compress(self, text: str) -> str:
        if not text.strip():
            return text

        tokens = self._tokenize_with_positions(text)
        if not tokens:
            return text

        word_tokens = [t for t in tokens if t["is_word"]]
        if not word_tokens:
            return text

        token_frequencies = Counter(t["normalized"] for t in word_tokens)
        total_words = len(word_tokens)

        self_info = self._calculate_self_information(token_frequencies, total_words)

        segments = self._segment_document(text)
        mutual_info = self._calculate_mutual_information(tokens, segments, token_frequencies)

        sentence_boundaries = self._identify_sentence_boundaries(tokens)

        target_compression_ratio = 0.5
        target_tokens = int(total_words * target_compression_ratio)

        selected_indices = set()
        selected_coverage = Counter[str]()

        iteration = 0
        max_iterations = target_tokens * 2

        while len(selected_indices) < target_tokens and iteration < max_iterations:
            iteration += 1
            scores = self._score_tokens(tokens, self_info, mutual_info, selected_coverage)
            scores.sort(key=lambda x: -x[0])

            found_new = False
            for score, token_info in scores:
                idx = token_info["index"]
                if idx in selected_indices:
                    continue

                normalized = token_info["normalized"]
                
                redundancy_threshold = 0.3 if len(selected_indices) < target_tokens * 0.6 else 0.1
                if total_words > 0:
                    redundancy_ratio = selected_coverage[normalized] / max(1, token_frequencies[normalized])
                    if redundancy_ratio > redundancy_threshold:
                        continue

                selected_indices.add(idx)
                selected_coverage[normalized] += 1
                found_new = True
                break

            if not found_new:
                break

        result_segments = []
        prev_kept = False
        
        for i, token_info in enumerate(tokens):
            keep_token = False
            
            if token_info["is_word"]:
                if i in selected_indices:
                    keep_token = True
            elif token_info["is_punctuation"]:
                keep_token = True
            elif token_info["is_space"]:
                if prev_kept and i < len(tokens) - 1:
                    next_token = tokens[i + 1]
                    if next_token["is_word"] and (i + 1) in selected_indices:
                        keep_token = True
                    elif next_token["is_punctuation"]:
                        keep_token = True
                    elif (i + 1) in sentence_boundaries:
                        keep_token = True
            
            if keep_token:
                result_segments.append(token_info["text"])
                prev_kept = True
            else:
                prev_kept = False

        compressed = "".join(result_segments)

        if not compressed.strip():
            return text

        return compressed

