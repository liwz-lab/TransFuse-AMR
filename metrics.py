"""Per-task and macro evaluation for TransRoute-AMR."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .data import LABEL_MAP, parse_label


def task_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=np.float64)
    ph = (p >= threshold).astype(int)
    tp = int(((ph == 1) & (y == 1)).sum())
    fn = int(((ph == 0) & (y == 1)).sum())
    fp = int(((ph == 1) & (y == 0)).sum())
    tn = int(((ph == 0) & (y == 0)).sum())
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "acc": float((ph == y).mean()),
        "f1": float(f1_score(y, ph, zero_division=0)),
        "sens": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "spec": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
    }


def evaluate_predictions(
    probs: np.ndarray,
    df: pd.DataFrame,
    tasks: Sequence[Tuple[str, str]],
    min_pos: int = 1,
    min_neg: int = 1,
    threshold: float = 0.5,
) -> Dict:
    """Compute per-task metrics, macro means and per-species means.

    A task is evaluated when the labelled subset contains at least `min_pos`
    resistant and `min_neg` susceptible rows. Predictions may be NaN for rows
    that do not belong to the task's organism; those rows are ignored.
    """
    probs = np.asarray(probs, dtype=np.float64)
    if probs.shape != (len(df), len(tasks)):
        raise ValueError(f"probs shape {probs.shape} != ({len(df)}, {len(tasks)})")
    rows: Dict[str, Dict] = {}
    for j, (bact, drug) in enumerate(tasks):
        if drug not in df.columns:
            continue
        y_raw = df[drug]
        if y_raw.dtype.kind in "if":
            y_num = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
            y = np.where((y_num == 0) | (y_num == 1), y_num, np.nan)
        else:
            y = np.array([parse_label(v) for v in y_raw], dtype=float)
            y[y < 0] = np.nan
        p = probs[:, j]
        in_org = (df["Organism"].astype(str).str.strip() == bact).to_numpy()
        mask = np.isfinite(y) & np.isfinite(p) & in_org
        if mask.sum() == 0:
            continue
        yy = y[mask].astype(int)
        pp = p[mask]
        npos = int((yy == 1).sum())
        nneg = int((yy == 0).sum())
        if npos < min_pos or nneg < min_neg:
            continue
        r = task_metrics(yy, pp, threshold=threshold)
        r.update(n=int(mask.sum()), npos=npos, nneg=nneg)
        rows[drug] = r

    if not rows:
        raise RuntimeError("No task has enough positive/negative labels for evaluation.")
    keys = list(rows)
    macro = {
        k: float(np.mean([rows[t][k] for t in keys]))
        for k in ("auroc", "auprc", "acc", "f1", "sens", "spec")
    }
    per_species: Dict[str, Dict] = {}
    for bact in sorted({t.split("\u2014")[0] for t in keys}):
        ks = [t for t in keys if t.startswith(bact + "\u2014")]
        sp = {k: float(np.mean([rows[t][k] for t in ks]))
              for k in ("auroc", "auprc", "acc", "f1", "sens", "spec")}
        sp["n_tasks"] = len(ks)
        per_species[bact] = sp
    n_all = sum(rows[t]["n"] for t in keys)
    npos_all = sum(rows[t]["npos"] for t in keys)
    return {
        "macro": macro,
        "n_tasks": len(keys),
        "n_eval_rows": int(n_all),
        "positive_rate": float(npos_all / max(n_all, 1)),
        "per_species": per_species,
        "per_task": rows,
    }
