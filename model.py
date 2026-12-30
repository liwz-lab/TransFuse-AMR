"""TransRoute-AMR network architecture (r11_mix_on).

Two towers are fused by bidirectional cross-attention:
  * Text tower   : DistilBERT-style clinical language model with LoRA adapters.
  * Tabular tower: feature-token Transformer with a mixed tokenizer:
        - discrete columns -> quantile-bin token embeddings (+ [MISS] token)
        - continuous columns -> feature-wise linear projection (+ miss embedding)
  * Fusion       : text->table and table->text cross-attention, gated pooling + FFN.
  * Prediction   : one binary head per organism, emitting a logit pair per drug.
"""
from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

try:  # PEFT is required to rebuild the LoRA-wrapped text tower.
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError:  # pragma: no cover - gives a clear error only when LoRA is used
    LoraConfig = TaskType = get_peft_model = None


def safe_species_key(name: str) -> str:
    """Deterministic ModuleDict key for an organism name."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


class TabularTransformerEncoder(nn.Module):
    """Feature-token Transformer with the r11 mixed tokenizer."""

    def __init__(
        self,
        num_features: int,
        embed_dim: int = 128,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.2,
        tokenizer: str = "mix",
        pool: str = "mean",
        use_miss_token: bool = True,
        bin_num: int = 16,
        pad_mask: bool = True,
    ):
        super().__init__()
        if tokenizer != "mix" or pool != "mean":
            raise ValueError("This release implements the r11 configuration (mix / mean).")
        self.num_features = num_features
        self.embed_dim = embed_dim
        self.tokenizer = tokenizer
        self.pool = pool
        self.use_miss_token = use_miss_token
        self.bin_num = bin_num
        self.pad_mask = pad_mask

        bound = 1.0 / math.sqrt(embed_dim)
        # Continuous path: x_j * w_j + b_j
        self.feat_weight = nn.Parameter(
            torch.empty(num_features, embed_dim).uniform_(-bound, bound)
        )
        self.feat_bias = nn.Parameter(torch.zeros(num_features, embed_dim))
        # Discrete path: shared quantile vocabulary + per-column identity embedding
        self.bin_emb = nn.Embedding(bin_num + 1, embed_dim)  # last entry = [MISS]
        nn.init.normal_(self.bin_emb.weight, std=0.02)
        self.bin_feat_emb = nn.Parameter(torch.randn(num_features, embed_dim) * 0.02)
        # Quantile cut points and per-column discrete/continuous switch
        self.register_buffer("bin_edges", torch.zeros(num_features, max(bin_num - 1, 1)))
        self.register_buffer("disc_mask", torch.ones(num_features))
        if use_miss_token:
            self.miss_emb = nn.Parameter(torch.zeros(num_features, embed_dim))

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        b, f = x.shape
        z = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4)
        # id = number of cut points strictly below z (matches torch.bucketize(right=False))
        ids = (z.unsqueeze(-1) > self.bin_edges.unsqueeze(0)).sum(-1).long()
        if mask is not None:
            ids = torch.where(mask > 0, ids, torch.full_like(ids, self.bin_num))
        x_bin = self.bin_emb(ids) + self.bin_feat_emb.unsqueeze(0)

        x_cont = z.unsqueeze(-1) * self.feat_weight.unsqueeze(0) + self.feat_bias.unsqueeze(0)
        if self.use_miss_token and mask is not None:
            m = mask.unsqueeze(-1).float()
            x_cont = x_cont * m + self.miss_emb.unsqueeze(0) * (1.0 - m)

        d = self.disc_mask.view(1, f, 1)
        tokens = x_bin * d + x_cont * (1.0 - d)

        # Missing positions are excluded from attention keys and from mean pooling.
        key_padding_mask = (mask == 0) if (self.pad_mask and mask is not None) else None
        out = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        out = self.norm(out)
        if mask is not None:
            w = mask.unsqueeze(-1).float()
            pooled = (out * w).sum(1) / w.sum(1).clamp(min=1e-8)
        else:
            pooled = out.mean(1)
        return out, pooled


class CrossModalFusion(nn.Module):
    """Bidirectional cross-attention fusion with a gated residual output."""

    def __init__(self, text_dim: int, tab_dim: int, hidden_dim: int = 512,
                 num_heads: int = 8, dropout: float = 0.2):
        super().__init__()
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.tab_proj = nn.Linear(tab_dim, hidden_dim)
        self.text_queries_tab = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.tab_queries_text = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_text = nn.LayerNorm(hidden_dim)
        self.norm_tab = nn.LayerNorm(hidden_dim)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.LayerNorm(hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    @staticmethod
    def _masked_mean(seq: torch.Tensor, key_padding_mask: torch.Tensor | None):
        if key_padding_mask is not None:
            valid = (~key_padding_mask).float().unsqueeze(-1)
        else:
            valid = torch.ones(*seq.shape[:2], 1, device=seq.device)
        return (seq * valid).sum(1) / valid.sum(1).clamp(min=1e-8)

    def forward(self, text_seq, tab_seq, text_key_padding_mask=None, tab_key_padding_mask=None):
        t = self.text_proj(text_seq)
        v = self.tab_proj(tab_seq)

        t_cross, _ = self.text_queries_tab(t, v, v, key_padding_mask=tab_key_padding_mask)
        t_enh = self.norm_text(t + t_cross)
        v_cross, _ = self.tab_queries_text(v, t, t, key_padding_mask=text_key_padding_mask)
        v_enh = self.norm_tab(v + v_cross)

        t_pool = self._masked_mean(t_enh, text_key_padding_mask)
        v_pool = self._masked_mean(v_enh, tab_key_padding_mask)
        concat = torch.cat([t_pool, v_pool], dim=-1)
        g = self.gate(concat)
        fused = g * t_pool + (1.0 - g) * v_pool
        return self.ffn(concat) + fused


class BinaryHead(nn.Module):
    def __init__(self, input_dim: int, num_drugs: int = 1, dropout: float = 0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_drugs * 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x).view(x.size(0), -1, 2)


class TransRouteAMR(nn.Module):
    """r11_mix_on: BERT(LoRA) + mixed-tokenizer tabular Transformer + cross fusion."""

    def __init__(
        self,
        bact_drug_map: Dict[str, List[str]],
        num_feature_dim: int = 241,
        bert_model_name: str = "checkpoints/bert_medical",
        fusion_hidden_dim: int = 512,
        tab_embed_dim: int = 128,
        tab_depth: int = 2,
        tab_num_heads: int = 8,
        tab_dropout: float = 0.2,
        bin_num: int = 16,
        use_lora: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        head_dropout: float = 0.3,
    ):
        super().__init__()
        self.bact_drug_map = bact_drug_map
        self.name_to_key_map = {b: safe_species_key(b) for b in bact_drug_map}
        self.use_lora = use_lora

        # ---------------- text tower ----------------
        self.bert = AutoModel.from_pretrained(bert_model_name).float()
        if use_lora:
            if get_peft_model is None:
                raise ImportError("Install `peft` to load the LoRA-adapted text tower.")
            lora_cfg = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False,
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                target_modules=["q_lin", "v_lin", "query", "value"],
            )
            self.bert = get_peft_model(self.bert, lora_cfg)
        self.text_dim = self.bert.config.hidden_size
        self.text_adapter = nn.Sequential(
            nn.Linear(self.text_dim, self.text_dim),
            nn.LayerNorm(self.text_dim),
            nn.Dropout(0.1),
        )

        # ---------------- tabular tower ----------------
        self.tabular_encoder = TabularTransformerEncoder(
            num_features=num_feature_dim,
            embed_dim=tab_embed_dim,
            depth=tab_depth,
            num_heads=tab_num_heads,
            dropout=tab_dropout,
            tokenizer="mix",
            pool="mean",
            use_miss_token=True,
            bin_num=bin_num,
            pad_mask=True,
        )
        self.tab_dim = tab_embed_dim

        # ---------------- fusion & heads ----------------
        self.fusion = CrossModalFusion(
            text_dim=self.text_dim,
            tab_dim=self.tab_dim,
            hidden_dim=fusion_hidden_dim,
            num_heads=8,
            dropout=0.2,
        )
        # Species auxiliary logits (unused by the main objective, kept for checkpoint parity).
        self.bacteria_classifier = nn.Linear(fusion_hidden_dim, len(bact_drug_map))
        self.heads = nn.ModuleDict(
            {
                self.name_to_key_map[b]: BinaryHead(fusion_hidden_dim, len(drugs), head_dropout)
                for b, drugs in bact_drug_map.items()
            }
        )
        self.task_index: Dict[Tuple[str, str], int] = {}
        k = 0
        for bact_name, drugs in bact_drug_map.items():
            for drug in drugs:
                self.task_index[(bact_name, drug)] = k
                k += 1
        self.num_tasks = k

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        tabular_data: torch.Tensor,
        tabular_mask: torch.Tensor,
        bact_names: List[str],
    ):
        """Return {organism: (batch_positions, logits[n, n_drugs, 2])}."""
        bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_seq = self.text_adapter(bert_out.last_hidden_state)
        tab_tokens, _ = self.tabular_encoder(tabular_data, tabular_mask)

        fused = self.fusion(
            text_seq,
            tab_tokens,
            text_key_padding_mask=(attention_mask == 0),
            tab_key_padding_mask=(tabular_mask == 0),
        )
        results = {}
        bact_names = list(bact_names)
        for bact in sorted(set(bact_names)):
            positions = [i for i, b in enumerate(bact_names) if b == bact]
            idx = torch.tensor(positions, device=fused.device)
            logits = self.heads[self.name_to_key_map[bact]](fused[idx])
            results[bact] = (positions, logits)
        return results
