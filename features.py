"""Prepare features for the frozen CatBoost and listwise Transformer blend."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

import retrieval_signals
import semantic_signals
from text_signals import TEXT_FEATURES


TRAIN_END = 3
VALIDATION_DAY = 4
KEYS = ["search_id", "item_id"]
CATEGORICAL = ["category", "location_id"]
NUMERIC = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]
FEATURES = NUMERIC + CATEGORICAL + ["pctr_rank", "pctr_gap", "price_to_query_median"]
CATBOOST_FEATURES = [
    *FEATURES,
    *TEXT_FEATURES,
    *semantic_signals.SEMANTIC_FEATURES,
    *retrieval_signals.RETRIEVAL_TEXT_FEATURES,
    *retrieval_signals.SEARCH_FEATURES,
]


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.")
    return requested


def load_model_frame(csv_path: Path, *, train_csv: Path, has_target: bool, device: str) -> pd.DataFrame:
    types = {name: np.float32 for name in NUMERIC}
    types.update({name: np.int32 for name in CATEGORICAL})
    types.update(dict.fromkeys(KEYS, str))
    types["day"] = np.int8
    if has_target:
        types["target"] = np.int8

    frame = pd.read_csv(csv_path, usecols=list(types), dtype=types)
    if frame.empty or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError(f"{csv_path}: expected a nonempty frame with unique candidate pairs")
    frame.sort_values("search_id", kind="stable", inplace=True)
    frame["group"] = pd.factorize(frame["search_id"], sort=False)[0]
    groups = frame.groupby("group", sort=False)
    if groups["day"].nunique().max() != 1:
        raise ValueError("A search spans multiple days")
    frame["pctr_rank"] = groups["pctr"].rank(method="min", ascending=False).astype(np.float32)
    frame["pctr_gap"] = groups["pctr"].transform("max") - frame["pctr"]
    median_price = groups["price"].transform("median")
    frame["price_to_query_median"] = frame["price"] / median_price.where(median_price > 0)
    del groups

    if not retrieval_signals.cache_path(csv_path, TRAIN_END).is_file():
        retrieval_signals.build_cache(csv_path, TRAIN_END, fit_csv_path=train_csv)
    frame = retrieval_signals.add_retrieval_text(frame, csv_path, TRAIN_END)
    if not semantic_signals.cache_path(csv_path).is_file():
        semantic_signals.build_cache(csv_path, batch_size=512, device=device)
    frame = semantic_signals.add_semantic_signals(frame, csv_path)
    return retrieval_signals.add_search_context(frame)


def ndcg_at_10(frame: pd.DataFrame, scores: np.ndarray) -> tuple[float, int]:
    """Stepik's linear-gain NDCG averaged across searches with an action."""
    groups = frame["group"].to_numpy()
    items = frame["item_id"].to_numpy()
    gain = frame["target"].to_numpy()
    actual_order = np.lexsort((items, -np.asarray(scores), groups))
    ideal_order = np.lexsort((items, -gain, groups))
    group_sizes = np.unique(groups, return_counts=True)[1]
    starts = np.r_[0, np.cumsum(group_sizes)[:-1]]
    positions = np.arange(len(groups)) - np.repeat(starts, group_sizes)
    discount = np.where(positions < 10, 1 / np.log2(positions + 2), 0)
    actual = np.add.reduceat(discount * gain[actual_order], starts)
    ideal = np.add.reduceat(discount * gain[ideal_order], starts)
    valid = ideal > 0
    return float(np.mean(actual[valid] / ideal[valid])), int(valid.sum())
