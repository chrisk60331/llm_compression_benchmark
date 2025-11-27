from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path

from base import CompressionExperiment, ExperimentMetadata


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
WORD_PATTERN = re.compile(r"\w+")
MIN_PHRASE_FREQ = 2
MIN_NGRAM_LENGTH = 2
MAX_NGRAM_LENGTH = 5
HIGH_REDUNDANCY_THRESHOLD = 30.0
MEDIUM_REDUNDANCY_THRESHOLD = 15.0
LOW_REDUNDANCY_THRESHOLD = 6.0
MIN_FREQ_FOR_REMOVAL = 5


def extract_words(text: str) -> list[tuple[int, str]]:
    """Extract words with their start positions."""
    words: list[tuple[int, str]] = []
    for match in WORD_PATTERN.finditer(text):
        words.append((match.start(), match.group()))
    return words


def extract_ngrams(words: list[tuple[int, str]], text: str, min_n: int, max_n: int) -> list[dict[str, object]]:
    """Extract n-grams of length min_n to max_n with position tracking."""
    ngrams: list[dict[str, object]] = []
    for i in range(len(words)):
        for n in range(min_n, min(max_n + 1, len(words) - i + 1)):
            if i + n > len(words):
                break
            
            start_pos = words[i][0]
            end_pos = words[i+n-1][0] + len(words[i+n-1][1])
            phrase_text = text[start_pos:end_pos].strip()
            
            if not phrase_text:
                continue
            
            phrase_words = [w[1] for w in words[i:i+n]]
            phrase_key = " ".join(w.lower() for w in phrase_words)
            
            ngrams.append({
                "phrase": phrase_text,
                "key": phrase_key,
                "start_pos": start_pos,
                "end_pos": end_pos,
                "word_start": i,
                "word_end": i + n,
                "length": n,
            })
    return ngrams


def calculate_redundancy_score(
    phrase: dict[str, object],
    frequency: int,
    total_phrases: int,
    phrase_frequencies: Counter[str],
) -> float:
    """Calculate redundancy score for a phrase."""
    length = phrase["length"]  # type: ignore[index]
    
    base_score = frequency * length
    
    context_factor = 1.0
    if frequency >= 3:
        context_factor = 1.5
    if frequency >= 5:
        context_factor = 2.0
    
    redundancy_score = base_score * context_factor
    return redundancy_score


def create_abbreviation(phrase: str) -> str:
    """Create a shorter abbreviation for a phrase, preserving key characters."""
    words = phrase.split()
    if len(words) <= 1:
        return phrase
    
    if len(words) == 2:
        w1, w2 = words
        if len(w1) >= 4 and len(w2) >= 4:
            return w1[:4] + w2[:3]
        elif len(w1) >= 3 and len(w2) >= 3:
            return w1[:3] + w2[:3]
        return phrase
    
    if len(words) == 3:
        return words[0][:3] + words[1][:2] + words[2][:3] if all(len(w) >= 2 for w in words) else phrase
    
    first_letters = "".join(w[0].upper() if w else "" for w in words if w)
    if len(first_letters) >= 2 and len(first_letters) <= 5:
        return first_letters
    
    return words[0][:4] + words[-1][:2] if len(words) >= 2 and len(words[0]) >= 4 else phrase


class HybridPhraseCompressionExperiment(CompressionExperiment):
    """Compress text using hybrid phrase-level compression techniques."""

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        if not text.strip():
            return text
        
        words = extract_words(text)
        if len(words) < MIN_NGRAM_LENGTH:
            return text
        
        ngrams = extract_ngrams(words, text, MIN_NGRAM_LENGTH, MAX_NGRAM_LENGTH)
        if not ngrams:
            return text
        
        phrase_frequencies: Counter[str] = Counter()
        for ngram in ngrams:
            key = ngram["key"]  # type: ignore[index]
            phrase_frequencies[key] += 1
        
        total_phrases = len(ngrams)
        if total_phrases == 0:
            return text
        
        redundancy_scores: list[tuple[float, dict[str, object]]] = []
        for ngram in ngrams:
            key = ngram["key"]  # type: ignore[index]
            frequency = phrase_frequencies[key]
            if frequency < MIN_PHRASE_FREQ:
                continue
            
            score = calculate_redundancy_score(
                ngram, frequency, total_phrases, phrase_frequencies
            )
            redundancy_scores.append((score, ngram))
        
        redundancy_scores.sort(key=lambda x: -x[0])
        
        processed_ranges: set[tuple[int, int]] = set()
        phrase_replacements: dict[str, str] = {}
        range_actions: list[tuple[int, int, str | None]] = []
        
        for score, ngram in redundancy_scores:
            start_pos = ngram["start_pos"]  # type: ignore[index]
            end_pos = ngram["end_pos"]  # type: ignore[index]
            phrase_key = ngram["key"]  # type: ignore[index]
            phrase_text = ngram["phrase"]  # type: ignore[index]
            
            if (start_pos, end_pos) in processed_ranges:
                continue
            
            range_overlaps = any(
                start_pos < other_end and end_pos > other_start
                for other_start, other_end in processed_ranges
            )
            if range_overlaps:
                continue
            
            if score >= HIGH_REDUNDANCY_THRESHOLD and frequency >= MIN_FREQ_FOR_REMOVAL:
                occurrences = [
                    (ng["start_pos"], ng["end_pos"])
                    for ng in ngrams
                    if ng["key"] == phrase_key  # type: ignore[index]
                ]
                occurrences.sort()
                
                keep_count = max(1, frequency // 3)
                for i, (occ_start, occ_end) in enumerate(occurrences):
                    if i < keep_count:
                        continue
                    if (occ_start, occ_end) in processed_ranges:
                        continue
                    
                    range_actions.append((occ_start, occ_end, None))
                    processed_ranges.add((occ_start, occ_end))
            
            elif score >= MEDIUM_REDUNDANCY_THRESHOLD:
                if phrase_key not in phrase_replacements:
                    abbreviation = create_abbreviation(phrase_text)
                    phrase_replacements[phrase_key] = abbreviation
                
                replacement = phrase_replacements[phrase_key]
                occurrences = [
                    (ng["start_pos"], ng["end_pos"])
                    for ng in ngrams
                    if ng["key"] == phrase_key  # type: ignore[index]
                ]
                
                for occ_start, occ_end in occurrences:
                    if (occ_start, occ_end) in processed_ranges:
                        continue
                    
                    original_phrase = text[occ_start:occ_end]
                    if len(replacement) < len(original_phrase):
                        range_actions.append((occ_start, occ_end, replacement))
                        processed_ranges.add((occ_start, occ_end))
            
            elif score >= LOW_REDUNDANCY_THRESHOLD:
                if phrase_key not in phrase_replacements:
                    merged = phrase_text.replace(" ", "")
                    if len(merged) < len(phrase_text):
                        phrase_replacements[phrase_key] = merged
                
                replacement = phrase_replacements.get(phrase_key)
                if replacement:
                    occurrences = [
                        (ng["start_pos"], ng["end_pos"])
                        for ng in ngrams
                        if ng["key"] == phrase_key  # type: ignore[index]
                    ]
                    
                    for occ_start, occ_end in occurrences:
                        if (occ_start, occ_end) in processed_ranges:
                            continue
                        
                        original_phrase = text[occ_start:occ_end]
                        if len(replacement) < len(original_phrase):
                            range_actions.append((occ_start, occ_end, replacement))
                            processed_ranges.add((occ_start, occ_end))
        
        if not range_actions:
            return text
        
        range_actions.sort(key=lambda x: (x[0], x[1]))
        
        result_parts: list[str] = []
        last_pos = 0
        
        for start, end, replacement in range_actions:
            if start > last_pos:
                result_parts.append(text[last_pos:start])
            
            if replacement is not None:
                result_parts.append(replacement)
            
            last_pos = end
        
        if last_pos < len(text):
            result_parts.append(text[last_pos:])
        
        result = "".join(result_parts)
        return result if result.strip() else text

