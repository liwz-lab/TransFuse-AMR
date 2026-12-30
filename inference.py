"""Inference helpers for TransRoute-AMR."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import AMRDataset, collate_fn


@torch.no_grad()
def predict_cohort(
    model: torch.nn.Module,
    df: pd.DataFrame,
    features: np.ndarray,
    masks: np.ndarray,
    tokenizer,
    bact_drug_map: Dict[str, List[str]],
    tasks: Sequence[Tuple[str, str]],
    device: torch.device,
    batch_size: int = 128,
    max_len: int = 512,
    num_workers: int = 0,
) -> np.ndarray:
    """Return positive-class probabilities with shape (len(df), len(tasks)).

    Rows are inferred organism by organism; entries for tasks outside the row's
    organism stay NaN, matching the evaluation convention.
    """
    model.eval()
    df = df.reset_index(drop=True)
    n = len(df)
    probs = np.full((n, len(tasks)), np.nan, dtype=np.float32)
    task_to_idx = {t: i for i, t in enumerate(tasks)}

    for bact, drugs in bact_drug_map.items():
        sub = df[df["Organism"].astype(str).str.strip() == bact]
        if len(sub) == 0:
            continue
        gidx = sub.index.values
        ds = AMRDataset(
            sub.reset_index(drop=True),
            tokenizer,
            bact_drug_map,
            features[gidx],
            masks[gidx],
            max_len=max_len,
            dynamic_pad=True,
        )
        loader = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
        )
        offset = 0
        for input_ids, attention_mask, tabular, tab_mask, bact_names, _ in loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            tabular = tabular.to(device)
            tab_mask = tab_mask.to(device)
            out = model(input_ids, attention_mask, tabular, tab_mask, bact_names)
            for bb, (positions, logits) in out.items():
                pr = torch.softmax(logits, dim=-1)[:, :, 1].cpu().numpy()
                idx_local = np.asarray(positions)
                for di, drug in enumerate(bact_drug_map[bb]):
                    probs[gidx[offset + idx_local], task_to_idx[(bb, drug)]] = pr[:, di]
            offset += input_ids.shape[0]
    return probs
