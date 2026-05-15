from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable, List

import spacy


_SPECIAL_CHAR_PATTERN = re.compile(r"[^a-z0-9\s]")
_MULTISPACE_PATTERN = re.compile(r"\s+")


@lru_cache(maxsize=1)
def get_spacy_model():
    try:
        return spacy.load("en_core_web_sm", disable=["parser", "ner"])
    except OSError as exc:
        raise RuntimeError(
            "spaCy model 'en_core_web_sm' is not installed. "
            "Run: python -m spacy download en_core_web_sm"
        ) from exc


def combine_title_text(title: str, text: str) -> str:
    title_part = title if isinstance(title, str) else ""
    text_part = text if isinstance(text, str) else ""
    return f"{title_part.strip()} {text_part.strip()}".strip()


def normalize_text(text: str) -> str:
    lowered = str(text).lower()
    cleaned = _SPECIAL_CHAR_PATTERN.sub(" ", lowered)
    return _MULTISPACE_PATTERN.sub(" ", cleaned).strip()


def preprocess_text(text: str) -> str:
    normalized = normalize_text(text)
    if not normalized:
        return ""

    doc = get_spacy_model()(normalized)
    tokens = []
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space:
            continue
        lemma = token.lemma_.strip().lower()
        if not lemma or lemma == "-pron-":
            continue
        if not lemma.isalnum():
            continue
        tokens.append(lemma)
    return " ".join(tokens)


def preprocess_texts(texts: Iterable[str], batch_size: int = 64) -> List[str]:
    normalized_texts = [normalize_text(text) for text in texts]
    if not normalized_texts:
        return []

    nlp = get_spacy_model()
    processed: List[str] = []
    for doc in nlp.pipe(normalized_texts, batch_size=batch_size):
        tokens = []
        for token in doc:
            if token.is_stop or token.is_punct or token.is_space:
                continue
            lemma = token.lemma_.strip().lower()
            if not lemma or lemma == "-pron-":
                continue
            if not lemma.isalnum():
                continue
            tokens.append(lemma)
        processed.append(" ".join(tokens))
    return processed
