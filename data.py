"""Data loading, feature normalization and batching for TransRoute-AMR."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

LABEL_MAP = {
    "susceptible": 0,
    "s": 0,
    "intermediate": 1,
    "i": 1,
    "resistant": 1,
    "r": 1,
}
TEXT_COL = "aggregated_comorbidities_text"


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_cohort_meta(data_dir: str):
    """Load task map and ordered feature list for a cohort directory."""
    bact_drug_map = read_json(os.path.join(data_dir, "bact_drug_map.json"))
    feature_config = read_json(os.path.join(data_dir, "feature_config.json"))
    feature_cols = feature_config["feature_cols"]
    return bact_drug_map, feature_cols


def ordered_tasks(bact_drug_map: Dict[str, List[str]]) -> List[Tuple[str, str]]:
    return [(b, d) for b in bact_drug_map for d in bact_drug_map[b]]


def load_split(data_dir: str, split: str, feature_cols: Optional[Sequence[str]] = None):
    """Read one split: returns (df, features[float32], masks[uint8])."""
    df = pd.read_parquet(os.path.join(data_dir, f"{split}.parquet")).reset_index(drop=True)
    feat = pd.read_parquet(os.path.join(data_dir, f"{split}_features.parquet"))
    mask = pd.read_parquet(os.path.join(data_dir, f"{split}_masks.parquet"))
    if feature_cols is not None:
        feat = feat[list(feature_cols)]
        mask = mask[list(feature_cols)]
    return (
        df,
        feat.to_numpy(dtype=np.float32),
        (mask.to_numpy() > 0).astype(np.uint8),
    )


def compute_normalization(features: np.ndarray, masks: np.ndarray):
    """Observed-only z-score statistics (float64) computed on the training split."""
    x = np.asarray(features, dtype=np.float64)
    valid = np.asarray(masks) > 0
    cnt = valid.sum(axis=0).astype(np.float64)
    cnt[cnt == 0] = 1.0
    mean = np.where(valid, x, 0.0).sum(axis=0) / cnt
    var = np.where(valid, (x - mean) ** 2, 0.0).sum(axis=0) / cnt
    std = np.sqrt(var)
    std[std < 1e-6] = 1.0
    return mean, std


def apply_normalization(features: np.ndarray, mean: np.ndarray, std: np.ndarray):
    """Per-feature z-score using float64 statistics, stored back as float32."""
    return ((np.asarray(features, dtype=np.float64) - mean) / std).astype(np.float32)


def build_tokenizer_metadata(
    z_train: np.ndarray,
    mask_train: np.ndarray,
    num_bins: int = 16,
    mix_max_levels: int = 16,
):
    """Quantile cut points (per column, F x (K-1)) and discrete-column mask (F,)."""
    n_features = z_train.shape[1]
    valid = mask_train > 0
    qs = np.linspace(0.0, 100.0, num_bins + 1)[1:-1]
    bin_edges = np.zeros((n_features, num_bins - 1), dtype=np.float32)
    n_unique = np.zeros(n_features, dtype=np.int32)
    for j in range(n_features):
        v = z_train[valid[:, j], j]
        if v.size == 0:
            continue
        bin_edges[j] = np.percentile(v, qs).astype(np.float32)
        n_unique[j] = int(np.unique(v).size)
    disc_mask = (n_unique <= int(mix_max_levels)).astype(np.float32)
    return bin_edges, disc_mask


def save_statistics(
    path: str,
    mean: np.ndarray,
    std: np.ndarray,
    feature_cols: Sequence[str],
    bin_edges: np.ndarray,
    disc_mask: np.ndarray,
):
    np.savez(
        path,
        mean=np.asarray(mean, dtype=np.float64),
        std=np.asarray(std, dtype=np.float64),
        feature_cols=np.asarray(feature_cols, dtype=object),
        bin_edges=np.asarray(bin_edges, dtype=np.float32),
        disc_mask=np.asarray(disc_mask, dtype=np.float32),
    )


def load_statistics(path: str):
    s = np.load(path, allow_pickle=True)
    mean = np.asarray(s["mean"], dtype=np.float64)
    std = np.asarray(s["std"], dtype=np.float64)
    bin_edges = np.asarray(s["bin_edges"], dtype=np.float32)
    disc_mask = np.asarray(s["disc_mask"], dtype=np.float32)
    return mean, std, bin_edges, disc_mask


def parse_label(value) -> int:
    if isinstance(value, str):
        return int(LABEL_MAP.get(value.strip().lower(), -100))
    return -100


class AMRDataset(Dataset):
    """One example = (text ids, text mask, normalized table row, table mask, organism, targets)."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        bact_drug_map: Dict[str, List[str]],
        features: np.ndarray,
        masks: np.ndarray,
        max_len: int = 512,
        dynamic_pad: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.bact_drug_map = bact_drug_map
        self.features = features
        self.masks = masks
        self.max_len = max_len
        self.dynamic_pad = dynamic_pad

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        text_val = row[TEXT_COL]
        text = str(text_val) if pd.notna(text_val) else ""
        enc = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding=False if self.dynamic_pad else "max_length",
            truncation="longest_first",
            return_tensors="pt",
        )
        bact = row["Organism"]
        drug_cols = self.bact_drug_map[bact]
        targets = torch.tensor([parse_label(row[c]) for c in drug_cols], dtype=torch.long)
        return {
            "input_ids": enc["input_ids"].flatten(),
            "attention_mask": enc["attention_mask"].flatten(),
            "tabular_data": torch.tensor(self.features[idx], dtype=torch.float),
            "tabular_mask": torch.tensor(self.masks[idx], dtype=torch.float),
            "bact_name": bact,
            "target": targets,
        }


def collate_fn(batch, pad_token_id: int = 0):
    ids = [x["input_ids"] for x in batch]
    ams = [x["attention_mask"] for x in batch]
    length = max(t.numel() for t in ids)
    input_ids = torch.full((len(ids), length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(ids), length), dtype=torch.long)
    for i, (seq, am) in enumerate(zip(ids, ams)):
        n = seq.numel()
        input_ids[i, :n] = seq
        attention_mask[i, :n] = am
    return (
        input_ids,
        attention_mask,
        torch.stack([x["tabular_data"] for x in batch]),
        torch.stack([x["tabular_mask"] for x in batch]),
        [x["bact_name"] for x in batch],
        [x["target"] for x in batch],
    )

