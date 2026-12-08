"""Build lexical retrieval signals and relative candidate features for Avito Stepik."""

import argparse
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from text_signals import KEY_COLUMNS, TEXT_FEATURES, _represent, _signals


RETRIEVAL_TEXT_FEATURES = ["bm25_words", "char_3_5_cosine", "char_3_5_query_coverage"]
RANK_FEATURES = {
    "price": "price_search_percentile",
    "item_age_days": "age_search_percentile",
    "bm25_words": "bm25_search_percentile",
    "char_3_5_cosine": "char_cosine_search_percentile",
}
GAP_FEATURES = {
    "query_title_e5_cosine": "e5_gap_to_best",
    "bm25_words": "bm25_gap_to_best",
    "char_3_5_cosine": "char_cosine_gap_to_best",
}
SEARCH_FEATURES = ["search_size", "pctr_minus_search_median", *RANK_FEATURES.values(), *GAP_FEATURES.values()]
CHUNK_SIZE = 120_000
K1 = 1.2
B = 0.75


def cache_path(csv_path, train_end):
    return csv_path.with_name(f"{csv_path.name}.retrieval_train0_{train_end}.parquet")


def fit_bm25(csv_path, train_end):
    seen = set()
    document_frequency = Counter()
    total_words = 0
    for chunk in pd.read_csv(csv_path, usecols=["day", "title"], dtype={"day": np.int8, "title": str},
                             keep_default_na=False, chunksize=CHUNK_SIZE):
        for raw_title in chunk.loc[chunk.day.le(train_end), "title"].unique():
            title = _represent(raw_title)[0]
            if not title or title in seen:
                continue
            seen.add(title)
            words = title.split()
            document_frequency.update(set(words))
            total_words += len(words)
    documents = len(seen)
    if not documents:
        raise ValueError("BM25 training corpus is empty")
    idf = {term: math.log1p((documents - count + 0.5) / (count + 0.5))
           for term, count in document_frequency.items()}
    return idf, total_words / documents, documents


@lru_cache(maxsize=32_768)
def word_ngrams(word):
    padded = f" {word} "
    return frozenset(padded[start : start + size]
                     for size in (3, 4, 5) for start in range(len(padded) - size + 1))


@lru_cache(maxsize=16_384)
def char_ngrams(normalized):
    grams = set()
    for word in normalized.split():
        grams.update(word_ngrams(word))
    return frozenset(grams)


def retrieval_scores(raw_query, raw_title, idf, average_length):
    original = _signals(raw_query, raw_title)
    query, query_words, _, _ = _represent(raw_query)
    title, _, _, _ = _represent(raw_title)
    if not query or not title:
        return (*original, 0.0, 0.0, 0.0)
    title_words = title.split()
    counts = Counter(title_words)
    length_factor = K1 * (1 - B + B * len(title_words) / average_length)
    bm25 = sum(idf.get(word, 0.0) * tf * (K1 + 1) / (tf + length_factor)
               for word, tf in counts.items() if word in query_words)
    query_grams = char_ngrams(query)
    title_grams = char_ngrams(title)
    common = len(query_grams & title_grams)
    cosine = common / math.sqrt(len(query_grams) * len(title_grams))
    coverage = common / len(query_grams)
    return (*original, bm25, cosine, coverage)


def build_cache(csv_path, train_end, *, fit_csv_path=None):
    corpus = fit_csv_path if fit_csv_path is not None else csv_path
    idf, average_length, documents = fit_bm25(corpus, train_end)
    print(f"BM25 fit days 0–{train_end}: {documents:,} normalized titles, {len(idf):,} words, "
          f"mean length {average_length:.3f}", flush=True)
    columns = TEXT_FEATURES + RETRIEVAL_TEXT_FEATURES
    chunks = []
    rows = 0
    for chunk in pd.read_csv(csv_path, usecols=KEY_COLUMNS + ["query", "title"], dtype=str,
                             keep_default_na=False, chunksize=CHUNK_SIZE):
        scores = np.asarray([retrieval_scores(query, title, idf, average_length)
                             for query, title in zip(chunk.pop("query"), chunk.pop("title"))], dtype=np.float32)
        chunks.append(pd.concat([chunk.reset_index(drop=True), pd.DataFrame(scores, columns=columns)], axis=1))
        rows += len(chunk)
        if len(chunks) == 1 or len(chunks) % 4 == 0:
            print(f"Retrieval features: {rows:,} candidate pairs", flush=True)
    features = pd.concat(chunks, ignore_index=True)
    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate query/item pairs in retrieval cache")
    destination = cache_path(csv_path, train_end)
    temporary = destination.with_suffix(".tmp.parquet")
    features.to_parquet(temporary, index=False)
    temporary.replace(destination)
    print(f"Saved {rows:,} candidate pairs to {destination.name}", flush=True)


def add_retrieval_text(frame, csv_path, train_end):
    columns = TEXT_FEATURES + RETRIEVAL_TEXT_FEATURES
    cached = pd.read_parquet(cache_path(csv_path, train_end), columns=KEY_COLUMNS + columns)
    pairs = pd.MultiIndex.from_frame(cached[KEY_COLUMNS])
    positions = pairs.get_indexer(pd.MultiIndex.from_frame(frame[KEY_COLUMNS]))
    if (positions < 0).any():
        raise ValueError("Missing search/item pairs in retrieval feature cache")
    aligned = cached[columns].to_numpy(dtype=np.float32)[positions]
    return frame.assign(**dict(zip(columns, aligned.T)))


def add_search_context(frame):
    groups = frame.groupby("group", sort=False)
    values = {
        "search_size": groups["pctr"].transform("size"),
        "pctr_minus_search_median": frame["pctr"] - groups["pctr"].transform("median"),
    }
    for name, output in RANK_FEATURES.items():
        values[output] = groups[name].rank(method="average", pct=True)
    for name, output in GAP_FEATURES.items():
        values[output] = groups[name].transform("max") - frame[name]
    return frame.assign(**{name: value.astype(np.float32) for name, value in values.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--train-end", type=int, required=True)
    parser.add_argument("--fit-csv", type=Path, help="Use a separate training CSV as the BM25 corpus.")
    args = parser.parse_args()
    build_cache(args.csv_path, args.train_end, fit_csv_path=args.fit_csv)
