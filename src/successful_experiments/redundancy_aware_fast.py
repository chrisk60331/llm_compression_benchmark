from __future__ import annotations

"""
Fast variant of RedundancyAwareExperiment tailored for very long documents.
"""

import math
import re
import heapq
from collections import Counter, defaultdict

from base import CompressionExperiment

TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|\w+")
NGRAM_SIZE = 8
TARGET_RATIO = 0.38


class FastRedundancyAwareExperiment(CompressionExperiment):
    """
    Fast Redundancy-Aware Token Selection (Fast-RATS).

    Mirrors the behaviour of successful_experiments.redundancy_aware while
    allowing further optimizations geared toward multi-hundred-thousand-token
    documents.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def _tokenize(self, text: str) -> list[dict]:
        """Tokenize preserving position, whitespace, and token type."""
        segments = TOKEN_PATTERN.findall(text)
        tokens = []
        for idx, segment in enumerate(segments):
            is_space = segment.isspace()
            is_punct = bool(re.fullmatch(r"[^\w\s]", segment))
            is_word = bool(re.fullmatch(r"\w+", segment))
            norm = segment.lower() if is_word else segment
            tokens.append(
                {
                    "idx": idx,
                    "text": segment,
                    "norm": norm,
                    "is_space": is_space,
                    "is_punct": is_punct,
                    "is_word": is_word,
                }
            )
        return tokens

    def _calculate_entropy_scores(self, tokens: list[dict]) -> dict[str, float]:
        """Score tokens by information content: -log2(freq/total)."""
        word_tokens = [t for t in tokens if t["is_word"]]
        total = len(word_tokens)
        freq = Counter(t["norm"] for t in word_tokens)
        scores = {}
        for tok, count in freq.items():
            prob = count / total if total else 0
            scores[tok] = -math.log2(prob) if prob else 0.0
        return scores

    def _find_redundant_ngrams(
        self,
        word_positions: list[int],
        word_ids: list[int],
    ) -> dict[int, int]:
        """
        Find repeated n-grams and return position -> occurrence_number mapping.
        Uses a rolling hash over normalized word ids to avoid huge tuple
        allocations for each sliding window.
        """
        word_count = len(word_positions)
        if word_count < NGRAM_SIZE:
            return {}

        base = 257
        mod = 1_000_000_007
        base_pow = pow(base, NGRAM_SIZE - 1, mod)

        seen_hashes: dict[int, list[int]] = defaultdict(list)
        duplicate_groups: dict[int, list[int]] = {}
        group_lookup: dict[int, int] = {}

        hash_val = 0
        for idx, token_id in enumerate(word_ids):
            hash_val = (hash_val * base + token_id) % mod
            if idx >= NGRAM_SIZE:
                remove = (word_ids[idx - NGRAM_SIZE] * base_pow) % mod
                hash_val = (hash_val - remove) % mod
            if idx < NGRAM_SIZE - 1:
                continue

            start = idx - NGRAM_SIZE + 1
            matches = seen_hashes.get(hash_val, [])
            matched_start = None
            for prev_start in matches:
                # Guard against hash collisions by verifying ids
                window_match = True
                for offset in range(NGRAM_SIZE):
                    if word_ids[prev_start + offset] != word_ids[start + offset]:
                        window_match = False
                        break
                if window_match:
                    matched_start = prev_start
                    break

            if matched_start is not None:
                canonical = group_lookup.get(matched_start)
                if canonical is None:
                    canonical = matched_start
                    group_lookup[matched_start] = canonical
                    duplicate_groups[canonical] = [matched_start]
                duplicate_groups[canonical].append(start)
                group_lookup[start] = canonical

            seen_hashes[hash_val].append(start)

        position_occurrence: dict[int, int] = defaultdict(lambda: 0)
        for occurrences in duplicate_groups.values():
            if len(occurrences) < 2:
                continue
            for occ_idx, start in enumerate(occurrences):
                for offset in range(NGRAM_SIZE):
                    pos = word_positions[start + offset]
                    if occ_idx > position_occurrence[pos]:
                        position_occurrence[pos] = occ_idx

        return position_occurrence

    def _select_tokens(self, tokens: list[dict]) -> set[int]:
        """
        Select tokens using proportional coverage with redundancy awareness.

        Uses per-word min-heaps to keep only the highest-scoring instances,
        avoiding a full sort and allowing early exit once the quota is satisfied.
        """
        word_positions: list[int] = []
        word_ids: list[int] = []
        vocab: dict[str, int] = {}
        freq: Counter[str] = Counter()

        for idx, tok in enumerate(tokens):
            if not tok["is_word"]:
                continue
            word_positions.append(idx)
            norm = tok["norm"]
            freq[norm] += 1
            norm_id = vocab.get(norm)
            if norm_id is None:
                norm_id = len(vocab) + 1
                vocab[norm] = norm_id
            word_ids.append(norm_id)

        entropy_scores = self._calculate_entropy_scores(tokens)
        redundancy_map = self._find_redundant_ngrams(word_positions, word_ids)

        keep_targets = {norm: max(1, int(count * TARGET_RATIO)) for norm, count in freq.items()}
        heaps: dict[str, list[tuple[float, int]]] = {norm: [] for norm in freq}

        for position in word_positions:
            norm = tokens[position]["norm"]
            entropy = entropy_scores.get(norm, 0.0)
            redundancy_level = redundancy_map.get(position, 0)
            score = entropy / (1.0 + redundancy_level * 0.5)

            heap = heaps[norm]
            target = keep_targets[norm]
            if len(heap) < target:
                heapq.heappush(heap, (score, position))
            else:
                if score > heap[0][0]:
                    heapq.heapreplace(heap, (score, position))

        keep_indices = {idx for heap in heaps.values() for _, idx in heap}
        return keep_indices

    def _reconstruct(self, tokens: list[dict], keep_indices: set[int]) -> str:
        """Reconstruct text, keeping all punctuation for structure."""
        result = []
        prev_kept = False

        for i, tok in enumerate(tokens):
            if tok["is_word"]:
                if i in keep_indices:
                    result.append(tok["text"])
                    prev_kept = True
                else:
                    prev_kept = False
            elif tok["is_punct"]:
                result.append(tok["text"])
                prev_kept = True
            elif tok["is_space"]:
                if prev_kept and i + 1 < len(tokens):
                    next_tok = tokens[i + 1]
                    next_is_kept = (
                        next_tok["is_word"] and (i + 1) in keep_indices
                    ) or next_tok["is_punct"]
                    if next_is_kept:
                        result.append(tok["text"])

        return "".join(result)

    def compress(self, text: str) -> str:
        tokens = self._tokenize(text)
        word_tokens = [t for t in tokens if t["is_word"]]

        if len(word_tokens) < NGRAM_SIZE:
            return text

        keep_indices = self._select_tokens(tokens)
        return self._reconstruct(tokens, keep_indices)


