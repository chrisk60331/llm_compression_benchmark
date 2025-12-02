from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

from base import CompressionExperiment


TOKEN_PATTERN = re.compile(r"\s+|[^\w\s]|\w+")
NGRAM_SIZE = 8
TARGET_RATIO = 0.38


class RedundancyAwareExperiment(CompressionExperiment):
    """
    Redundancy-Aware Token Selection (RATS).
    
    Uses proportional coverage: keeps a fraction of each token type's instances
    proportional to desired compression, prioritizing non-redundant positions.
    Guarantees at least one instance of every unique token is preserved.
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
            tokens.append({
                "idx": idx,
                "text": segment,
                "norm": norm,
                "is_space": is_space,
                "is_punct": is_punct,
                "is_word": is_word,
            })
        return tokens

    def _calculate_entropy_scores(self, tokens: list[dict]) -> dict[str, float]:
        """Score tokens by information content: -log2(freq/total)."""
        word_tokens = [t for t in tokens if t["is_word"]]
        total = len(word_tokens)
        freq = Counter(t["norm"] for t in word_tokens)
        scores = {}
        for tok, count in freq.items():
            prob = count / total
            scores[tok] = -math.log2(prob)
        return scores

    def _find_redundant_ngrams(self, tokens: list[dict]) -> dict[int, int]:
        """
        Find repeated n-grams and return position -> occurrence_number mapping.
        First occurrence = 0, second = 1, etc.
        """
        word_positions = [(i, t) for i, t in enumerate(tokens) if t["is_word"]]
        ngram_positions: dict[tuple, list[list[int]]] = defaultdict(list)
        
        for start in range(len(word_positions) - NGRAM_SIZE + 1):
            ngram = tuple(word_positions[j][1]["norm"] for j in range(start, start + NGRAM_SIZE))
            positions_in_ngram = [word_positions[j][0] for j in range(start, start + NGRAM_SIZE)]
            ngram_positions[ngram].append(positions_in_ngram)
        
        position_occurrence: dict[int, int] = defaultdict(lambda: 0)
        for ngram, occurrences in ngram_positions.items():
            if len(occurrences) > 1:
                for occ_idx, positions in enumerate(occurrences):
                    for pos in positions:
                        position_occurrence[pos] = max(position_occurrence[pos], occ_idx)
        
        return position_occurrence

    def _select_tokens(self, tokens: list[dict]) -> set[int]:
        """
        Select tokens using proportional coverage with redundancy awareness.
        
        Key insight: To maximize F1 at compression ratio K, keep K fraction of
        each token type's instances. Prioritize first occurrences and 
        non-redundant positions.
        """
        word_indices = [i for i, t in enumerate(tokens) if t["is_word"]]
        freq = Counter(tokens[i]["norm"] for i in word_indices)
        entropy_scores = self._calculate_entropy_scores(tokens)
        redundancy_map = self._find_redundant_ngrams(tokens)
        
        token_instances: dict[str, list[tuple[float, int]]] = defaultdict(list)
        for i in word_indices:
            norm = tokens[i]["norm"]
            entropy = entropy_scores.get(norm, 0.0)
            redundancy_level = redundancy_map.get(i, 0)
            score = entropy / (1.0 + redundancy_level * 0.5)
            token_instances[norm].append((score, i))
        
        for norm in token_instances:
            token_instances[norm].sort(key=lambda x: -x[0])
        
        keep_indices = set()
        for norm, instances in token_instances.items():
            count = freq[norm]
            keep_count = max(1, int(count * TARGET_RATIO))
            for _, idx in instances[:keep_count]:
                keep_indices.add(idx)
        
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
                    next_is_kept = (next_tok["is_word"] and (i + 1) in keep_indices) or next_tok["is_punct"]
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

