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
- `long_document_focus`: hierarchical sampler for very large JSON corpora; trims oversized arrays/dicts and performs entropy-weighted text compression while preserving head/middle/tail context.
- `stream_window_sampler`: deterministic head/tail plus evenly spaced window sampler that preserves coverage with string slicing only, targeting near-control runtime on massive documents.

## Benchmark running
### Token Compression
This just compresses and counts tokens
```bash
~/tokens$ uv run src/benchmark.py food_facts.json
| experiment           |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|----------------------|-------------------|---------------------|---------------------|------------|----------------|
| control              |             13579 |               13579 |              1      |     1      |         0.0151 |
| auto_semantic_hybrid |             13579 |                9294 |              0.6844 |     0.7984 |         0.017  |

~/tokens$ uv run src/benchmark.py history.json
| experiment           |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|----------------------|-------------------|---------------------|---------------------|------------|----------------|
| control              |             57224 |               57224 |              1      |     1      |         0.0645 |
| auto_semantic_hybrid |             57224 |               35613 |              0.6223 |     0.8335 |         0.1795 |

~/tokens$ uv run src/benchmark.py  laureate.json
| experiment           |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|----------------------|-------------------|---------------------|---------------------|------------|----------------|
| control              |            136429 |              136429 |               1     |     1      |         0.1654 |
| auto_semantic_hybrid |            136429 |               80761 |               0.592 |     0.8882 |         0.4543 |

~/tokens$ uv run src/benchmark.py history4.json
| experiment           |   baseline_tokens |   compressed_tokens |   compression_ratio |   token_f1 |   duration (s) |
|----------------------|-------------------|---------------------|---------------------|------------|----------------|
| control              |            176811 |              176811 |              1      |     1      |         0.2    |
| auto_semantic_hybrid |            176811 |               67082 |              0.3794 |     0.5487 |         0.1404 |
```
### With LLM summarization
We can see how our experiments affect actual completions
```bash
~/tokens$ uv run src/summarize_benchmark.py food_facts.json
| file            | experiment           | compression_ratio   | f1_score   | duration (s)   | token/f1   |
|-----------------|----------------------|---------------------|------------|----------------|------------|
| food_facts.json | auto_semantic_hybrid | 0.6844              | 0.6166     | 0.0156         | 0.00006634 |
| food_facts.json | control              | 1.0                 | 0.5599     | 0.0412         | 0.00004123 |

~/tokens$ uv run src/summarize_benchmark.py history.json
| file         | experiment           | compression_ratio   | f1_score   | duration (s)   | token/f1   |
|--------------|----------------------|---------------------|------------|----------------|------------|
| history.json | auto_semantic_hybrid | 0.6223              | 0.635      | 0.1784         | 0.00001783 |
| history.json | control              | 1.0                 | 0.6209     | 0.1034         | 0.00001085 |


~/tokens$ uv run src/summarize_benchmark.py history4.json
| file          | experiment           | compression_ratio   | f1_score   | duration (s)   | token/f1   |
|---------------|----------------------|---------------------|------------|----------------|------------|
| history4.json | auto_semantic_hybrid | 0.3794              | 0.4173     | 0.14           | 0.00000622 |
| history4.json | control              | 1.0                 | 0.4118     | 0.2384         | 0.00000233 |
```

