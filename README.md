# Token Compression Benchmark

Utilities to benchmark custom text compression strategies with respect to token counts (via `tiktoken`), and quality metrics (token-level F1).

## Adding Experiments

1. Create a new module inside `experiments/`.
2. Subclass `CompressionExperiment` from `experiments.base`.
3. Implement `load_source()` and `compress(text)` to describe your strategy. Each experiment should read from a file in `data/` to keep inputs reproducible.
4. Ensure the class exposes unique metadata so the runner can display it cleanly.

Any new module inside `experiments/` is auto-discovered the next time you run the benchmark. See `src/experiments/vowel_strip.py` and `src/experiments/history_keywords.py` for reference implementations targeting `data/42.txt` and `data/history.txt`.


## Active experiments
- `control`: passthrough baseline that just reports the uncompressed file so we can compare other runs against it.
- `adaptive_token_drop`: scans the document for globally frequent stop words, punctuation, and other low-information tokens, then drops a capped number of them while keeping the original ordering.
- `structure_aware_cover`: parses structured JSON and trims each text field proportionally, ensuring every unique token survives at least once and trimming number-heavy spans more aggressively.
- `spacy_keyword`: runs spaCy over the text and keeps just the non-function-word tokens (mostly verbs/adjectives), producing a quick keyword dump.
- `novelty_preserving_cover`: walks the JSON tree, scores sentences by rarity and depth, and keeps a quota of the most novel lines that together cover as much unique information as possible.

## Benchmark running
### Token Compression
This just compresses and counts tokens
```bash
~/tokens$ uv run python src/benchmark.py food_facts.json
| experiment               |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|--------------------------|-------------------|---------------------|---------------------|------------|----------------|
| control                  |             13579 |               13579 |              1      |     1      |         0.0167 |
| structure_aware_cover    |             13579 |               12841 |              0.9457 |     0.9706 |         0.0171 |
| adaptive_token_drop      |             13579 |               13423 |              0.9885 |     0.9023 |         0.0712 |
| spacy_keyword            |             13579 |                7911 |              0.5826 |     0.7294 |         0.7017 |
| novelty_preserving_cover |             13579 |                7867 |              0.5794 |     0.4609 |         0.0274 |
~/tokens$ uv run python src/benchmark.py history.json
| experiment               |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|--------------------------|-------------------|---------------------|---------------------|------------|----------------|
| control                  |             57224 |               57224 |              1      |     1      |         0.0683 |
| adaptive_token_drop      |             57224 |               55378 |              0.9677 |     0.9195 |         0.1822 |
| structure_aware_cover    |             57224 |               34932 |              0.6104 |     0.8893 |         0.0739 |
| spacy_keyword            |             57224 |               24978 |              0.4365 |     0.4743 |         7.1442 |
| novelty_preserving_cover |             57224 |               23301 |              0.4072 |     0.4716 |         0.0917 |
```
### With LLM summarization
We can see how our experiments affect actua completions
```bash
~/tokens$ uv run src/summarize_benchmark.py history.json
| file                                  | experiment               |   original_tokens |   compressed_tokens |   llm_summary_tokens |   reference_summary_tokens |   compression_ratio |   f1_score |   duration (s) |
|---------------------------------------|--------------------------|-------------------|---------------------|----------------------|----------------------------|---------------------|------------|----------------|
| /Users/chris/tokens/data/history.json | adaptive_token_drop      |             57224 |               55378 |                  334 |                        326 |              0.9677 |     0.7145 |         0.1534 |
| /Users/chris/tokens/data/history.json | spacy_keyword            |             57224 |               24978 |                  299 |                        326 |              0.4365 |     0.6298 |         6.9903 |
| /Users/chris/tokens/data/history.json | novelty_preserving_cover |             57224 |               23301 |                  292 |                        326 |              0.4072 |     0.616  |         0.1384 |
| /Users/chris/tokens/data/history.json | structure_aware_cover    |             57224 |               34932 |                  356 |                        326 |              0.6104 |     0.5601 |         0.1126 |
| /Users/chris/tokens/data/history.json | control                  |             57224 |               57224 |                  336 |                        326 |              1      |     0.5534 |         0.1032 |

~/tokens$ uv run src/summarize_benchmark.py food_facts.json
| file                                     | experiment               |   original_tokens |   compressed_tokens |   llm_summary_tokens |   reference_summary_tokens |   compression_ratio |   f1_score |   duration (s) |
|------------------------------------------|--------------------------|-------------------|---------------------|----------------------|----------------------------|---------------------|------------|----------------|
| /Users/chris/tokens/data/food_facts.json | control                  |             13579 |               13579 |                  297 |                        400 |              1      |     0.6477 |         0.043  |
| /Users/chris/tokens/data/food_facts.json | adaptive_token_drop      |             13579 |               13423 |                  273 |                        400 |              0.9885 |     0.6032 |         0.0373 |
| /Users/chris/tokens/data/food_facts.json | structure_aware_cover    |             13579 |               12841 |                  284 |                        400 |              0.9457 |     0.5587 |         0.0497 |
| /Users/chris/tokens/data/food_facts.json | spacy_keyword            |             13579 |                7911 |                  282 |                        400 |              0.5826 |     0.5541 |         0.6064 |
| /Users/chris/tokens/data/food_facts.json | novelty_preserving_cover |             13579 |                7867 |                  230 |                        400 |              0.5794 |     0.5128 |         0.06   |

```

