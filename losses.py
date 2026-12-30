"""Task-weighted focal loss and class/task balancing for multi-task AMR training."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from .data import LABEL_MAP


class TaskWeightComputer:
    """Per-task class priors (dynamic alpha) and inverse-prevalence task weights.

    For every (organism, drug) task:
      alpha_c  = balanced class weight, normalized so the two classes average 1;
      task_w   = clip(log(1 / (positive_rate + 1e-3) + 1), 1, 5)  (rarer resistance -> higher weight)
    Tasks with fewer than `min_samples` labelled rows get neutral weights.
    """

    def __init__(self, bact_drug_map: Dict[str, List[str]]):
        self.bact_drug_map = bact_drug_map
        self._alpha = {}
        self._task_w = {}
        self._n = {}

    def fit(self, train_df, min_samples: int = 5):
        s_labels = [k for k, v in LABEL_MAP.items() if v == 0]
        ir_labels = [k for k, v in LABEL_MAP.items() if v == 1]
        for bact, drug_list in self.bact_drug_map.items():
            df_b = train_df[train_df["Organism"] == bact]
            for drug in drug_list:
                if drug not in df_b.columns or len(df_b) == 0:
                    continue
                col = df_b[drug].astype(str).str.strip().str.lower()
                n_s = int(col.isin(s_labels).sum())
                n_ir = int(col.isin(ir_labels).sum())
                n_total = n_s + n_ir
                if n_total < min_samples:
                    alpha_s, alpha_ir, task_w = 1.0, 1.0, 2.0
                else:
                    alpha_s = n_total / (2.0 * max(n_s, 1))
                    alpha_ir = n_total / (2.0 * max(n_ir, 1))
                    mean_a = (alpha_s + alpha_ir) / 2.0
                    alpha_s /= mean_a
                    alpha_ir /= mean_a
                    ir_ratio = n_ir / n_total
                    task_w = float(np.clip(np.log(1.0 / (ir_ratio + 1e-3) + 1.0), 1.0, 5.0))
                self._alpha[(bact, drug)] = [alpha_s, alpha_ir]
                self._task_w[(bact, drug)] = task_w
                self._n[(bact, drug)] = n_total

    def get_alpha(self, bact: str, drug: str, device):
        return torch.tensor(self._alpha.get((bact, drug), [1.0, 1.0]),
                            dtype=torch.float32, device=device)

    def get_task_weight(self, bact: str, drug: str) -> float:
        return float(self._task_w.get((bact, drug), 1.0))


def compute_drug_loss(
    outputs,
    targets_list,
    bact_drug_map,
    device,
    task_weight_computer: TaskWeightComputer,
    label_smoothing: float = 0.05,
    gamma: float = 0.0,
):
    """Task-weighted smoothed cross-entropy, averaged over all valid tasks in the batch.

    Mirrors the original binary FocalLoss (two classes, per-class alpha) and applies
    task weights after averaging each task over its labelled rows.
    """
    ls = float(label_smoothing)
    losses = []
    for bact, (indices, logits) in outputs.items():
        tgt = torch.stack([targets_list[i] for i in indices]).to(device)
        valid = tgt != -100
        if valid.sum() == 0:
            continue
        y = tgt.clamp(min=0)
        logp = F.log_softmax(logits, dim=-1)
        nll = -logp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        ce = (1.0 - 1.5 * ls) * nll - (ls / 2.0) * logp.sum(-1)
        if gamma > 0:
            ce = ce * (1.0 - torch.exp(-nll)) ** gamma

        alphas = torch.stack(
            [task_weight_computer.get_alpha(bact, d, device) for d in bact_drug_map[bact]]
        )  # (D, 2)
        cols = torch.arange(alphas.size(0), device=device).unsqueeze(0)
        ce = ce * alphas.t()[y, cols]

        vf = valid.float()
        per_task = (ce * vf).sum(0) / vf.sum(0).clamp(min=1.0)
        tw = torch.tensor(
            [task_weight_computer.get_task_weight(bact, d) for d in bact_drug_map[bact]],
            dtype=per_task.dtype,
            device=device,
        )
        per_task = per_task * tw
        n_ok = (vf.sum(0) > 0).to(per_task.dtype).sum()
        losses.append((per_task.sum(), n_ok))
    if not losses:
        return torch.tensor(0.0, device=device, requires_grad=True)
    total = torch.stack([t for t, _ in losses]).sum()
    count = torch.stack([n for _, n in losses]).sum().clamp(min=1.0)
    return total / count
