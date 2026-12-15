"""Document processing modules for PDF extraction, text cleaning, NLP entity extraction, and structuring."""

from __future__ import annotations

import nltk


def ensure_nltk_resources() -> None:
    """Ensure required NLTK corpora exist in fresh cloud/container environments."""
    checks = {
        "tokenizers/punkt_tab": "punkt_tab",
        "tokenizers/punkt": "punkt",
        "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
    }
    for resource_path, pkg in checks.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass


ensure_nltk_resources()
