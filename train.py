#!/usr/bin/env python
"""Train TransRoute-AMR (r11_mix_on) on the SE training split.

The recipe reproduces the released checkpoint:
  * mixed tokenizer (108 discrete columns -> 16-bin quantile embeddings, 133 continuous -> linear)
  * DistilBERT clinical text encoder with LoRA (first 2 epochs unfrozen, then frozen)
  * bidirectional cross-attention fusion + per-species binary heads
  * task-weighted class-balanced smoothed cross-entropy, AdamW + cosine schedule

Example:
    python scripts/train.py --data-dir data/SE --out-dir runs/r11_mix_on
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_scheduler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from transroute_amr.data import (  # noqa: E402
    AMRDataset,
    apply_normalization,
    build_tokenizer_metadata,
    collate_fn,
    compute_normalization,
    load_cohort_meta,
    load_split,
    ordered_tasks,
    save_statistics,
)
from transroute_amr.losses import TaskWeightComputer, compute_drug_loss  # noqa: E402
from transroute_amr.metrics import evaluate_predictions  # noqa: E402
from transroute_amr.model import TransRouteAMR  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="Train TransRoute-AMR (r11_mix_on).")
    ap.add_argument("--data-dir", default=str(ROOT / "data/SE"))
    ap.add_argument("--bert-model", default=str(ROOT / "checkpoints/bert_medical"))
    ap.add_argument("--out-dir", default=str(ROOT / "runs/r11_mix_on"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--bert-train-epochs", type=int, default=2,
                    help="Keep LoRA adapters trainable for this many initial epochs.")
    ap.add_argument("--bin-num", type=int, default=16)
    ap.add_argument("--mix-max-levels", type=int, default=16)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=0, help="Debug: steps per epoch.")
    ap.add_argument("--smoke-rows", type=int, default=0, help="Debug: subsample train rows.")
    return ap.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_lora_trainable(model: TransRouteAMR, trainable: bool):
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = trainable


@torch.no_grad()
def predict_loader(model, loader, device, bact_drug_map, task_to_idx, n_rows):
    model.eval()
    probs = np.full((n_rows, len(task_to_idx)), np.nan, dtype=np.float32)
    offset = 0
    for input_ids, attention_mask, tabular, tab_mask, bact_names, _targets in loader:
        batch_n = input_ids.shape[0]
        out = model(
            input_ids.to(device),
            attention_mask.to(device),
            tabular.to(device),
            tab_mask.to(device),
            bact_names,
        )
        for bact, (positions, logits) in out.items():
            pr = torch.softmax(logits, dim=-1)[:, :, 1].cpu().numpy()
            for di, drug in enumerate(bact_drug_map[bact]):
                probs[offset + np.asarray(positions), task_to_idx[(bact, drug)]] = pr[:, di]
        offset += batch_n
    return probs


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bact_drug_map, feature_cols = load_cohort_meta(args.data_dir)
    tasks = ordered_tasks(bact_drug_map)
    task_to_idx = {t: i for i, t in enumerate(tasks)}
    train_df, train_raw, train_masks = load_split(args.data_dir, "train", feature_cols)
    val_df, val_raw, val_masks = load_split(args.data_dir, "val", feature_cols)
    if args.smoke_rows > 0:
        rng = np.random.RandomState(0)
        idx = np.sort(rng.choice(len(train_df), min(args.smoke_rows, len(train_df)), replace=False))
        train_df = train_df.iloc[idx].reset_index(drop=True)
        train_raw, train_masks = train_raw[idx], train_masks[idx]

    # ---- normalization + mixed-tokenizer metadata (fit on training split only) ----
    mean, std = compute_normalization(train_raw, train_masks)
    train_z = apply_normalization(train_raw, mean, std)
    val_z = apply_normalization(val_raw, mean, std)
    bin_edges, disc_mask = build_tokenizer_metadata(
        train_z, train_masks, num_bins=args.bin_num, mix_max_levels=args.mix_max_levels
    )
    save_statistics(
        str(out_dir / "feat_norm_stats.npz"), mean, std, feature_cols, bin_edges, disc_mask
    )
    print(f"[data] train={len(train_df)} val={len(val_df)} features={len(feature_cols)} "
          f"discrete={int(disc_mask.sum())} continuous={int((disc_mask == 0).sum())}")

    tokenizer = AutoTokenizer.from_pretrained(args.bert_model)
    train_ds = AMRDataset(train_df, tokenizer, bact_drug_map, train_z, train_masks, max_len=args.max_len)
    val_ds = AMRDataset(val_df, tokenizer, bact_drug_map, val_z, val_masks, max_len=args.max_len)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = partial(collate_fn, pad_token_id=pad_id)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate,
        num_workers=args.num_workers, generator=gen,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate,
        num_workers=args.num_workers,
    )

    # ---- model / buffers ----
    model = TransRouteAMR(
        bact_drug_map=bact_drug_map,
        num_feature_dim=len(feature_cols),
        bert_model_name=args.bert_model,
        bin_num=args.bin_num,
        use_lora=True,
    ).to(device)
    with torch.no_grad():
        model.tabular_encoder.bin_edges.copy_(torch.from_numpy(bin_edges).to(device))
        model.tabular_encoder.disc_mask.copy_(torch.from_numpy(disc_mask).to(device))

    # ---- task weights + optimizer ----
    twc = TaskWeightComputer(bact_drug_map)
    twc.fit(train_df, min_samples=5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_scheduler(
        "cosine", optimizer=optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    config = {
        **vars(args),
        "num_feature_dim": len(feature_cols),
        "n_discrete": int(disc_mask.sum()),
        "n_continuous": int((disc_mask == 0).sum()),
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_tasks": len(tasks),
        "architecture": "TransRoute-AMR (r11_mix_on)",
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    best_auroc, best_epoch, best_summary = 0.0, 0, None
    t_start = time.time()
    for epoch in range(args.epochs):
        # LoRA is trainable during the first `bert_train_epochs`, then frozen.
        if epoch < args.bert_train_epochs:
            set_lora_trainable(model, True)
        else:
            set_lora_trainable(model, False)

        model.train()
        running, n_steps = 0.0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs} [train]", leave=False)
        for step, (input_ids, attention_mask, tabular, tab_mask, bact_names, targets) in enumerate(bar):
            optimizer.zero_grad()
            out = model(
                input_ids.to(device), attention_mask.to(device),
                tabular.to(device), tab_mask.to(device), bact_names,
            )
            loss = compute_drug_loss(
                out, targets, bact_drug_map, device, twc,
                label_smoothing=args.label_smoothing,
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            n_steps += 1
            bar.set_postfix(loss=f"{loss.item():.4f}")
            if args.max_steps > 0 and (step + 1) >= args.max_steps:
                break
        train_loss = running / max(n_steps, 1)

        val_probs = predict_loader(model, val_loader, device, bact_drug_map, task_to_idx, len(val_df))
        result = evaluate_predictions(val_probs, val_df, tasks, min_pos=1, min_neg=1)
        m = result["macro"]
        print(f"[epoch {epoch + 1:02d}] loss={train_loss:.4f} | val AUROC={m['auroc']:.4f} "
              f"AUPRC={m['auprc']:.4f} | elapsed={time.time() - t_start:.0f}s", flush=True)

        if m["auroc"] > best_auroc:
            best_auroc, best_epoch = m["auroc"], epoch + 1
            best_summary = {"macro": m, "n_tasks": result["n_tasks"]}
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "thresholds": {},
                    "summary": {
                        "macro_auroc": m["auroc"],
                        "macro_auprc": m["auprc"],
                        "macro_acc": m["acc"],
                        "macro_f1_r": m["f1"],
                        "macro_sens": m["sens"],
                        "macro_spec": m["spec"],
                        "n_tasks": result["n_tasks"],
                    },
                },
                out_dir / "best_model.pth",
            )
            with open(out_dir / "best_summary.json", "w", encoding="utf-8") as f:
                json.dump(
                    {"best_epoch": best_epoch, "best_auroc": best_auroc, "val": best_summary},
                    f, ensure_ascii=False, indent=2,
                )
            print(f"  * new best (epoch {best_epoch}, AUROC {best_auroc:.4f}) saved", flush=True)

    print(f"\nTraining finished. Best AUROC={best_auroc:.4f} @ epoch {best_epoch}. "
          f"Outputs: {out_dir}")


if __name__ == "__main__":
    main()
