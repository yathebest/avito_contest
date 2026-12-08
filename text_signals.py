"""Compute lexical relevance features from the supplied query and title."""

import re
import unicodedata
from functools import lru_cache

KEY_COLUMNS = ["search_id", "item_id"]
TEXT_FEATURES = [
    "text_query_missing",
    "text_title_missing",
    "text_exact",
    "text_phrase",
    "text_word_coverage",
    "text_word_jaccard",
    "text_number_coverage",
    "text_number_conflict",
    "text_model_coverage",
    "text_model_conflict",
]
WORDS = re.compile(r"[^\W_]+", flags=re.UNICODE)
DIGITS = re.compile(r"\d+")
REDACTED = re.compile(r"\[\s*скрыто\s*\]", flags=re.IGNORECASE)


@lru_cache(maxsize=32_768)
def _represent(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    words = WORDS.findall(REDACTED.sub(" ", normalized))
    tokens = frozenset(words)
    numbers = frozenset(DIGITS.findall(normalized))
    model_tokens = frozenset(
        word for word in tokens
        if len(word) >= 3 and DIGITS.search(word) and any(char.isalpha() for char in word)
    )
    return " ".join(words), tokens, numbers, model_tokens


def _coverage_and_conflict(query, title):
    if not query:
        return 0.0, False
    overlap = len(query & title)
    return overlap / len(query), bool(title and not overlap)


def _signals(query, title):
    query_text, query_words, query_numbers, query_models = _represent(query)
    title_text, title_words, title_numbers, title_models = _represent(title)
    overlap = len(query_words & title_words)
    num_coverage, num_conflict = _coverage_and_conflict(query_numbers, title_numbers)
    model_coverage, model_conflict = _coverage_and_conflict(query_models, title_models)
    return (
        not query_text,
        not title_text,
        bool(query_text and query_text == title_text),
        bool(query_text and f" {query_text} " in f" {title_text} "),
        overlap / max(1, len(query_words)),
        overlap / max(1, len(query_words | title_words)),
        num_coverage,
        num_conflict,
        model_coverage,
        model_conflict,
    )
