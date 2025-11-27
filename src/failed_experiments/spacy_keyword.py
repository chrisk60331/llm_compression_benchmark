from __future__ import annotations

from base import CompressionExperiment, ExperimentMetadata
from pathlib import Path

import spacy
import tiktoken

# Load a spaCy model (e.g., 'en_core_web_sm' for English)
nlp = spacy.load("en_core_web_sm")


class VectorCoverExperiment(CompressionExperiment):
    """
    Uses a greedy vector coverage algorithm to select the most information-dense
    chunks of the document.
    """

    def __init__(self, metadata) -> None:
        self.metadata = metadata

    def load_source(self) -> str:
        return self.metadata.source_path.read_text(encoding="utf-8")

    def compress(self, text: str) -> str:
        doc = nlp(text)
        keywords = " ".join([
            token.text 
            for token in doc 
            if token.pos_ not in [
                'PUNCT', 'NOUN', 'INTJ', 'PRON', 
                'AUX', 'X','SYM', 'SPACE', 
            ]
        ])

        return keywords

if __name__ == "__main__":
    DATA_DIR = Path(__file__).resolve().parents[2] / "data"

    experiment_metadata = ExperimentMetadata(
        name="spacy_keyword",
        description="",
        source_path=DATA_DIR / "food_facts.json",
    )
    experiment = VectorCoverExperiment(experiment_metadata)
    tokenizer = tiktoken.get_encoding("cl100k_base")
    print(experiment.run(tokenizer))