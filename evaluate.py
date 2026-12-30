#!/usr/bin/env python
"""Evaluate a TransRoute-AMR checkpoint on SE / UTSW / CNSZ.

Examples:
    python scripts/evaluate.py --cohort SE
    python scripts/evaluate.py --cohort UTSW --save-probs outputs/utsw_probs.npy
    python scripts/evaluate.py --cohort CNSZ --min-class 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transroute_amr.checkpoint import load_checkpoint  # noqa: E402
from transroute_amr.data import (  # noqa: E402
    apply_normalization,
    load_cohort_meta,
    load_split,
    load_statistics,
    ordered_tasks,
)
from transroute_amr.inference import predict_cohort  # noqa: E402
from transroute_amr.metrics import evaluate_predictions  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate TransRoute-AMR (r11_mix_on).")
    ap.add_argument("--cohort", default="SE", choices=["SE", "UTSW", "CNSZ"],
                    help="Evaluation cohort (default: SE).")
    ap.add_argument("--split", default=None,
                    help="Split name in the cohort directory (default: val for SE, test otherwise).")
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    ap.add_argument("--data-dir", default=None, help="Override path to a cohort directory.")
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints/r11_mix_on/best_model.pth"))
    ap.add_argument("--bert-model", default=str(ROOT / "checkpoints/bert_medical"))
    ap.add_argument("--stats", default=str(ROOT / "checkpoints/r11_mix_on/feat_norm_stats.npz"),
                    help="Training-set normalization / tokenizer statistics (.npz).")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--min-class", type=int, default=1,
                    help="Require at least this many positive and negative labels per task.")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--max-rows", type=int, default=0, help="Debug: evaluate only first N rows.")
    ap.add_argument("--out", default=None, help="Write metrics JSON to this path.")
    ap.add_argument("--save-probs", default=None, help="Save probability matrix (.npy) here.")
    return ap.parse_args()


def main():
    args = parse_args()
    data_dir = args.data_dir or os.path.join(args.data_root, args.cohort)
    split = args.split or ("val" if args.cohort == "SE" else "test")

    bact_drug_map, feature_cols = load_cohort_meta(data_dir)
    tasks = ordered_tasks(bact_drug_map)
    df, features, masks = load_split(data_dir, split, feature_cols)
    if args.max_rows > 0:
        df, features, masks = df.iloc[:args.max_rows].reset_index(drop=True), features[:args.max_rows], masks[:args.max_rows]

    mean, std, _bin_edges, _disc_mask = load_statistics(args.stats)
    if len(mean) != len(feature_cols):
        raise ValueError(f"stats dim {len(mean)} != feature dim {len(feature_cols)}")
    z = apply_normalization(features, mean, std)

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    device = torch.device(args.device)
    model, raw = load_checkpoint(args.checkpoint, args.bert_model, bact_drug_map, device=str(device))
    print(f"[eval] cohort={args.cohort} split={split} rows={len(df)} tasks={len(tasks)} "
          f"ckpt_epoch={raw.get('epoch')} device={device}")

    probs = predict_cohort(
        model, df, z, masks, tokenizer, bact_drug_map, tasks, device,
        batch_size=args.batch_size, max_len=args.max_len, num_workers=args.num_workers,
    )
    if args.save_probs:
        Path(args.save_probs).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_probs, probs)

    result = evaluate_predictions(
        probs, df, tasks, min_pos=args.min_class, min_neg=args.min_class,
        threshold=args.threshold,
    )
    m = result["macro"]
    print(f"\n=== {args.cohort} {split} | evaluated tasks={result['n_tasks']} | "
          f"n={result['n_eval_rows']} ===")
    print(f"AUROC {m['auroc']:.4f}  AUPRC {m['auprc']:.4f}  ACC {m['acc']:.4f}  "
          f"F1 {m['f1']:.4f}  Sens {m['sens']:.4f}  Spec {m['spec']:.4f}")
    print("\nPer species:")
    for bact, sp in result["per_species"].items():
        print(f"  {bact:<28} n_tasks={sp['n_tasks']:>2}  AUROC {sp['auroc']:.4f}  "
              f"AUPRC {sp['auprc']:.4f}  ACC {sp['acc']:.4f}  F1 {sp['f1']:.4f}  "
              f"Sens {sp['sens']:.4f}  Spec {sp['spec']:.4f}")

    payload = {
        "model": "TransRoute-AMR (r11_mix_on)",
        "cohort": args.cohort,
        "split": split,
        "n_rows": int(len(df)),
        "n_tasks": int(result["n_tasks"]),
        "min_class": int(args.min_class),
        "threshold": float(args.threshold),
        "macro": m,
        "per_species": result["per_species"],
        "per_task": result["per_task"],
    }
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
