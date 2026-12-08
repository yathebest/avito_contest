"""Listwise Transformer for scoring the candidates of an Avito search."""

import numpy as np
import torch
from torch import nn

from features import CATEGORICAL, FEATURES


CONTINUOUS = [feature for feature in FEATURES if feature not in CATEGORICAL]
BATCH_SIZE = 128


class ListwiseRanker(nn.Module):
    def __init__(self, feature_count, cardinalities):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(size, 8) for size in cardinalities)
        self.encode = nn.Sequential(
            nn.Linear(feature_count + 8 * len(cardinalities), 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=64, nhead=4, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.context = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.score = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 1))

    def forward(self, numeric, categorical, padding):
        categories = [embedding(categorical[..., index])
                      for index, embedding in enumerate(self.embeddings)]
        items = self.encode(torch.cat([numeric, *categories], dim=-1))
        contextual = self.context(items, src_key_padding_mask=padding)
        return self.score(contextual).squeeze(-1).float().masked_fill(padding, -1e9)


def _numeric(frame, continuous):
    values = frame[continuous].to_numpy(dtype=np.float32, copy=True)
    values[~np.isfinite(values)] = np.nan
    for column, name in enumerate(continuous):
        if name == "price_vs_user_logcat_median_7d":
            continue
        if name in {"price", "item_age_days", "price_to_query_median"} or name.endswith(("_views_7d", "_hours_since_view", "_price_7d")):
            values[:, column] = np.sign(values[:, column]) * np.log1p(np.abs(values[:, column]))
    return values


def _features(frame, continuous, center, scale, mappings):
    values = _numeric(frame, continuous)
    missing = ~np.isfinite(values)
    values = np.clip((values - center) / scale, -10, 10)
    values[missing] = 0
    encoded = np.column_stack([
        frame[name].map(mapping).fillna(0).to_numpy(dtype=np.int64)
        for name, mapping in mappings.items()
    ])
    return np.concatenate([values, missing.astype(np.float32)], axis=1), encoded


def _group_bounds(frame):
    groups = frame["group"].to_numpy()
    starts = np.r_[0, np.flatnonzero(groups[1:] != groups[:-1]) + 1]
    return starts, np.diff(starts, append=len(frame))


def _batches(starts, sizes, group_indices, rng=None):
    batches = []
    buckets = (sizes[group_indices] - 1) // 8
    for bucket in np.unique(buckets):
        indices = group_indices[buckets == bucket]
        if rng is not None:
            indices = rng.permutation(indices)
        batches.extend(indices[i:i+BATCH_SIZE] for i in range(0, len(indices), BATCH_SIZE))
    if rng is not None:
        rng.shuffle(batches)
    for batch in batches:
        positions = np.arange(sizes[batch].max())
        padding = positions[None, :] >= sizes[batch, None]
        rows = np.where(padding, 0, starts[batch, None] + positions[None, :])
        yield rows, padding


def _tensor(array, device):
    return torch.as_tensor(array, device=device)


def _predict(model, numeric, categorical, starts, sizes, device):
    predictions = np.empty(len(numeric), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for rows, padding in _batches(starts, sizes, np.arange(len(starts))):
            scores = model(_tensor(numeric[rows], device), _tensor(categorical[rows], device),
                           _tensor(padding, device)).cpu().numpy()
            predictions[rows[~padding]] = scores[~padding]
    return predictions


def fit_predict(train, validation, *, epochs, seed, device, text_features=(), on_epoch=None):
    """Train on complete positive searches and return scores in validation row order."""
    device = torch.device(device.lower())
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    continuous = [*CONTINUOUS, *text_features]
    raw = _numeric(train, continuous)
    center = np.nan_to_num(np.nanmean(raw, axis=0), nan=0.0)
    scale = np.nan_to_num(np.nanstd(raw, axis=0), nan=1.0)
    scale = np.where(scale > 1e-6, scale, 1.0)
    del raw
    mappings = {
        name: {int(value): index for index, value in enumerate(sorted(train[name].unique()), 1)}
        for name in CATEGORICAL
    }

    numeric, categorical = _features(train, continuous, center, scale, mappings)
    targets = train["target"].to_numpy(dtype=np.float32)
    starts, sizes = _group_bounds(train)
    positive = np.flatnonzero(np.add.reduceat(targets, starts) > 0)
    if len(positive) == 0:
        raise ValueError("Training requires at least one search with a positive gain")
    model = ListwiseRanker(numeric.shape[1], [len(v) + 1 for v in mappings.values()]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    val_numeric, val_categorical = _features(validation, continuous, center, scale, mappings)
    val_starts, val_sizes = _group_bounds(validation)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = torch.zeros((), device=device)
        for rows, padding in _batches(starts, sizes, positive, rng):
            gain = _tensor(np.where(padding, 0.0, targets[rows]), device)
            relevance = gain / gain.sum(dim=1, keepdim=True)
            optimizer.zero_grad(set_to_none=True)
            scores = model(_tensor(numeric[rows], device), _tensor(categorical[rows], device),
                           _tensor(padding, device))
            loss = -(relevance * scores.log_softmax(dim=1)).sum(dim=1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.detach() * len(rows)
        mean_loss = total_loss.item() / len(positive)
        print(f"Transformer epoch {epoch}/{epochs}: listwise loss {mean_loss:.6f}", flush=True)
        if on_epoch is not None or epoch == epochs:
            predictions = _predict(model, val_numeric, val_categorical, val_starts, val_sizes, device)
        if on_epoch is not None:
            on_epoch(epoch, mean_loss, predictions)

    checkpoint = {
        "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
        "continuous": continuous,
        "categorical": CATEGORICAL,
        "feature_center": center.tolist(),
        "feature_scale": scale.tolist(),
        "category_mappings": mappings,
        "epochs": epochs,
        "seed": seed,
    }
    return predictions, checkpoint
