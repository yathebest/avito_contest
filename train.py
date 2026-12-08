"""Train the two rankers of the Stepik 75/25 blend on days 0–3."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from catboost import CatBoostRanker, Pool

from features import (
    CATBOOST_FEATURES,
    CATEGORICAL,
    TRAIN_END,
    VALIDATION_DAY,
    load_model_frame,
    ndcg_at_10,
    resolve_device,
)
from listwise_transformer import fit_predict
from predict import zblend
from text_signals import TEXT_FEATURES


def train_models(frame: pd.DataFrame, models_dir: Path, device: str) -> None:
    train = frame.loc[frame.day.between(0, TRAIN_END)]
    validation = frame.loc[frame.day.eq(VALIDATION_DAY)]
    if train.empty or validation.empty or not validation.target.gt(0).any():
        raise ValueError("Expected training days 0–3 and a day-4 holdout with positive targets")
    print(f"Train: {len(train):,} candidates, {train.group.nunique():,} searches", flush=True)
    print(f"Validation: {len(validation):,} candidates, {validation.group.nunique():,} searches", flush=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    pool = Pool(train[CATBOOST_FEATURES], train.target, cat_features=CATEGORICAL, group_id=train.group)
    model = CatBoostRanker(
        loss_function="YetiRank",
        task_type="GPU" if device == "cuda" else "CPU",
        iterations=1000,
        learning_rate=0.1,
        depth=6,
        random_seed=42,
        thread_count=8,
        allow_writing_files=False,
        verbose=100,
    )
    model.fit(pool)
    model.save_model(str(models_dir / "catboost.cbm"))
    cat_scores = model.predict(validation[CATBOOST_FEATURES], thread_count=8)
    del pool

    transformer_scores, checkpoint = fit_predict(
        train, validation, epochs=6, seed=42, device=device, text_features=TEXT_FEATURES,
    )
    torch.save(checkpoint, models_dir / "transformer.pt")
    blend = zblend(cat_scores, transformer_scores, validation.group.to_numpy())
    for label, scores in [
        ("pCTR", validation.pctr.to_numpy()),
        ("CatBoost", cat_scores),
        ("Transformer", transformer_scores),
        ("75/25 blend", blend),
    ]:
        ndcg, searches = ndcg_at_10(validation, scores)
        print(f"Day {VALIDATION_DAY} {label}: NDCG@10 = {ndcg:.8f} ({searches:,} searches)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)
    train_csv = args.data_dir / "train.csv.gz"
    frame = load_model_frame(train_csv, train_csv=train_csv, has_target=True, device=device)
    train_models(frame, args.models_dir, device)


if __name__ == "__main__":
    main()
