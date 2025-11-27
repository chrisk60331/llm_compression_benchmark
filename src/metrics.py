from __future__ import annotations

from collections import Counter
import math
import re

from rouge_score import rouge_scorer
import sacrebleu

_WORD_PATTERN = re.compile(r"\w+|\S")
_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def tokenize(text: str) -> list[str]:
    return _WORD_PATTERN.findall(text.lower())


def token_f1(reference: str, candidate: str) -> float:
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0

    ref_counter = Counter(ref_tokens)
    cand_counter = Counter(cand_tokens)
    overlap = sum((ref_counter & cand_counter).values())

    precision = overlap / len(cand_tokens) if cand_tokens else 0.0
    recall = overlap / len(ref_tokens) if ref_tokens else 0.0
    if not precision or not recall:
        return 0.0

    return round((2 * precision * recall) / (precision + recall), 4)


def rouge_l_f1(reference: str, candidate: str) -> float:
    if not reference.strip() or not candidate.strip():
        return 0.0
    score = _rouge.score(reference, candidate)["rougeL"].fmeasure
    return round(score, 4)


def bleu_score(reference: str, candidate: str) -> float:
    if not candidate.strip():
        return 0.0
    result = sacrebleu.corpus_bleu(
        [candidate],
        [[reference]],
        tokenize="intl",
        smooth_method="exp",
    )
    return round(result.score / 100.0, 4)


def cosine_similarity(reference: str, candidate: str) -> float:
    ref_tokens = tokenize(reference)
    cand_tokens = tokenize(candidate)
    if not ref_tokens or not cand_tokens:
        return 0.0

    ref_counter = Counter(ref_tokens)
    cand_counter = Counter(cand_tokens)

    dot_product = sum(ref_counter[token] * cand_counter[token] for token in ref_counter)
    ref_norm = math.sqrt(sum(count * count for count in ref_counter.values()))
    cand_norm = math.sqrt(sum(count * count for count in cand_counter.values()))
    if not ref_norm or not cand_norm:
        return 0.0
    return round(dot_product / (ref_norm * cand_norm), 4)

