"""Produce frozen E5 similarity features for complete search results."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
KEY_COLUMNS = ["search_id", "item_id"]
SEMANTIC_FEATURES = ["query_title_e5_cosine", "query_title_e5_rank"]


def cache_path(csv_path):
    return csv_path.with_name(f"{csv_path.name}.e5_small.parquet")


def normalize_text(series):
    return series.str.replace(r"\[\s*скрыто\s*\]", " ", regex=True, case=False).str.strip()


def encode(texts, prefix, model, tokenizer, batch_size):
    import torch
    from torch.nn.functional import normalize

    order = np.argsort(texts.str.len().to_numpy(), kind="stable")
    vectors = np.empty((len(texts), model.config.hidden_size), dtype=np.float16)
    device = next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indexes = order[start : start + batch_size]
            batch = tokenizer(
                [prefix + value for value in texts[indexes]], padding=True,
                truncation=True, max_length=64, pad_to_multiple_of=8, return_tensors="pt",
            ).to(device)
            token_vectors = model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1)
            vectors[indexes] = normalize(pooled, p=2, dim=1).half().cpu().numpy()
            if start == 0 or start // batch_size % 100 == 99 or start + batch_size >= len(order):
                print(f"{prefix.strip()} {start + len(indexes):,}/{len(order):,}", flush=True)
    return vectors


def paired_cosine(queries, titles, query_codes, title_codes):
    scores = np.full(len(query_codes), np.nan, dtype=np.float32)
    rows = np.flatnonzero((query_codes >= 0) & (title_codes >= 0))
    for start in range(0, len(rows), 16_384):
        batch = rows[start : start + 16_384]
        left = queries[query_codes[batch]].astype(np.float32)
        right = titles[title_codes[batch]].astype(np.float32)
        dot = np.einsum("ij,ij->i", left, right)
        denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
        scores[batch] = np.clip(dot / denominator, -1.0, 1.0)
    if not np.isfinite(scores[rows]).all():
        raise ValueError("Invalid E5 cosine on a nonempty pair")
    return scores


def build_cache(csv_path, batch_size, *, device=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    source = pd.read_csv(csv_path, usecols=KEY_COLUMNS + ["query", "title"], dtype=str,
                         keep_default_na=False)
    if source.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate search/item pairs in semantic source")
    query_codes, queries = pd.factorize(normalize_text(source.pop("query")).replace("", np.nan))
    title_codes, titles = pd.factorize(normalize_text(source.pop("title")).replace("", np.nan))
    print(f"Pairs {len(source):,}; unique queries {len(queries):,}; unique titles {len(titles):,}", flush=True)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=dtype,
    ).to(device).eval()
    print(f"Encoder {MODEL_ID} ({MODEL_REVISION}), {device}, batch {batch_size}", flush=True)
    query_vectors = encode(pd.Index(queries), "query: ", model, tokenizer, batch_size)
    title_vectors = encode(pd.Index(titles), "passage: ", model, tokenizer, batch_size)
    source[SEMANTIC_FEATURES[0]] = paired_cosine(query_vectors, title_vectors, query_codes, title_codes)
    source[SEMANTIC_FEATURES[1]] = source.groupby("search_id", sort=False)[SEMANTIC_FEATURES[0]].rank(
        ascending=False, method="min",
    ).astype(np.float32)
    output = cache_path(csv_path)
    temporary = output.with_suffix(".tmp.parquet")
    source.to_parquet(temporary, index=False)
    temporary.replace(output)
    print(f"Saved {output.name} ({source[SEMANTIC_FEATURES[0]].notna().sum():,} matched pairs)", flush=True)


def add_semantic_signals(frame, csv_path):
    cache = pd.read_parquet(cache_path(csv_path), columns=KEY_COLUMNS + SEMANTIC_FEATURES)
    pairs = pd.MultiIndex.from_frame(cache[KEY_COLUMNS])
    positions = pairs.get_indexer(pd.MultiIndex.from_frame(frame[KEY_COLUMNS]))
    if (positions < 0).any():
        raise ValueError("Missing search/item pairs in semantic feature cache")
    aligned = cache[SEMANTIC_FEATURES].to_numpy(dtype=np.float32)[positions]
    return frame.assign(**dict(zip(SEMANTIC_FEATURES, aligned.T)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    build_cache(args.csv_path, args.batch_size)
