"""Score the Stepik test candidates and write the full and packed submissions."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRanker

from features import CATBOOST_FEATURES, CATEGORICAL, KEYS, load_model_frame, resolve_device
from listwise_transformer import CONTINUOUS, ListwiseRanker, _features, _group_bounds, _predict
from pack_submission import align_predictions, pack_submission
from text_signals import TEXT_FEATURES


CATBOOST_WEIGHT = 0.75
TRANSFORMER_WEIGHT = 0.25
STANDARD_DEVIATION_FLOOR = 1e-8


def predict_transformer(path, frame, starts, sizes, device):
    continuous = [*CONTINUOUS, *TEXT_FEATURES]
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (len(TEXT_FEATURES) != 10 or checkpoint["continuous"] != continuous
            or checkpoint["categorical"] != list(CATEGORICAL)
            or checkpoint["epochs"] != 6 or checkpoint["seed"] != 42):
        raise ValueError("Unexpected lexical Transformer checkpoint features or training settings")
    center = np.asarray(checkpoint["feature_center"], dtype=np.float32)
    scale = np.asarray(checkpoint["feature_scale"], dtype=np.float32)
    if (center.shape != (len(continuous),) or scale.shape != center.shape
            or not np.isfinite(center).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Invalid Transformer normalization in checkpoint")
    mappings = checkpoint["category_mappings"]
    if list(mappings) != list(CATEGORICAL) or any(
        sorted(mapping.values()) != list(range(1, len(mapping) + 1)) for mapping in mappings.values()
    ):
        raise ValueError("Invalid Transformer category mappings in checkpoint")

    numeric, categorical = _features(frame, continuous, center, scale, mappings)
    model = ListwiseRanker(numeric.shape[1], [len(mapping) + 1 for mapping in mappings.values()])
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return _predict(model.to(device), numeric, categorical, starts, sizes, device)


def search_zscore(scores, starts, sizes):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (sizes.sum(),) or not np.isfinite(scores).all():
        raise ValueError("Each model must return one finite score per candidate")
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    variances = np.add.reduceat(centered**2, starts) / sizes
    scales = np.maximum(np.sqrt(variances), STANDARD_DEVIATION_FLOOR)
    return centered / np.repeat(scales, sizes)


def zblend(catboost_scores, transformer_scores, groups):
    """Blend separately standardized scores within each complete search."""
    groups = np.asarray(groups)
    if groups.ndim != 1 or not len(groups) or not pd.Index(groups).is_monotonic_increasing:
        raise ValueError("The score blend requires nonempty sorted groups")
    sizes = np.unique(groups, return_counts=True)[1]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    return (CATBOOST_WEIGHT * search_zscore(catboost_scores, starts, sizes)
            + TRANSFORMER_WEIGHT * search_zscore(transformer_scores, starts, sizes))


def predict(frame, models_dir, device):
    required = {*KEYS, "group", *CATBOOST_FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {', '.join(sorted(missing))}")
    if frame.empty or not frame.columns.is_unique or frame.group.hasnans or not frame.group.is_monotonic_increasing:
        raise ValueError("Prediction requires a nonempty frame sorted by nonmissing group")
    groups = frame[["group", "search_id"]].drop_duplicates()
    if not groups.group.is_unique or not groups.search_id.is_unique:
        raise ValueError("Each candidate group must cover exactly one search")
    starts, sizes = _group_bounds(frame)

    catboost = CatBoostRanker().load_model(str(models_dir / "catboost.cbm"))
    if catboost.feature_names_ != list(CATBOOST_FEATURES) or catboost.tree_count_ != 1000:
        raise ValueError("Unexpected feature schema or tree count in CatBoost checkpoint")
    catboost_scores = catboost.predict(frame[list(CATBOOST_FEATURES)], thread_count=8)
    transformer_scores = predict_transformer(models_dir / "transformer.pt", frame, starts, sizes, device)
    return zblend(catboost_scores, transformer_scores, frame.group)


def save_submission(predictions, test_csv, sample_csv, output_dir):
    official_keys = pd.read_csv(test_csv, usecols=KEYS, dtype=str, keep_default_na=False)
    aligned = align_predictions(official_keys, predictions)
    if sample_csv.is_file():
        sample_keys = pd.read_csv(sample_csv, usecols=KEYS, dtype=str, keep_default_na=False)
        aligned = align_predictions(sample_keys, aligned)
    output_dir.mkdir(parents=True, exist_ok=True)
    submission = output_dir / "submission.csv"
    packed = output_dir / "submission-top10.txt"
    with TemporaryDirectory(dir=output_dir) as directory:
        csv_path = Path(directory) / submission.name
        top10_path = Path(directory) / packed.name
        aligned.to_csv(csv_path, index=False)
        on_disk = pd.read_csv(csv_path, dtype=dict.fromkeys(KEYS, str), keep_default_na=False,
                              float_precision="round_trip")
        verified = align_predictions(official_keys, on_disk)
        top10_path.write_text(pack_submission(verified), encoding="ascii", newline="\n")
        csv_path.replace(submission)
        top10_path.replace(packed)
    print(f"Wrote {submission} and {packed} for {len(aligned):,} candidates.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--models-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))

    test_csv = args.data_dir / "test.csv.gz"
    print(f"Preparing test features on {device}.", flush=True)
    frame = load_model_frame(test_csv, train_csv=args.data_dir / "train.csv.gz",
                             has_target=False, device=device)
    print(f"Scoring {len(frame):,} candidates.", flush=True)
    predictions = frame[list(KEYS)].assign(score=predict(frame, args.models_dir, torch.device(device)))
    del frame
    save_submission(predictions, test_csv, args.data_dir / "sample_submission.csv", args.output_dir)


if __name__ == "__main__":
    main()
