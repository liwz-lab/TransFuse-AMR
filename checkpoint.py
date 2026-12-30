"""Checkpoint loading utilities."""
from __future__ import annotations

from typing import Dict, List

import torch

from .model import TransRouteAMR


def load_checkpoint(
    ckpt_path: str,
    bert_model_path: str,
    bact_drug_map: Dict[str, List[str]],
    device: str = "cpu",
):
    """Build TransRoute-AMR from a training checkpoint and return (model, raw_ckpt)."""
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = raw["model_state"]
    num_features = int(state["tabular_encoder.feat_weight"].shape[0])
    bin_num = int(state["tabular_encoder.bin_emb.weight"].shape[0]) - 1
    model = TransRouteAMR(
        bact_drug_map=bact_drug_map,
        num_feature_dim=num_features,
        bert_model_name=bert_model_path,
        bin_num=bin_num,
        use_lora=True,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint/key mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    model.to(device)
    model.eval()
    return model, raw
