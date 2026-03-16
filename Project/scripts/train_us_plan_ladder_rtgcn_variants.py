#!/usr/bin/env python3
"""Quick RT-GCN variant sweep on the US parity ladder data.

This keeps the existing no-graph temporal baseline and the current
`rtgcn_static` model, then tests several graph-first variants that try to
improve Sharpe/IRR without changing the data protocol:
1) gated fusion of raw and graph-aware sequences,
2) mix-hop graph propagation at each time step,
3) teleport residuals back to the raw sequence,
4) JK-style averaging over intermediate graph states.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.train_us_plan_ladder as tpl


PARADIGM_SPECS: dict[str, dict[str, str]] = {
    "no_graph_temporal": {"kind": "no_graph"},
    "rtgcn_static": {"kind": "rtgcn"},
    "rtgcn_gated": {"kind": "rtgcn"},
    "rtgcn_mixhop": {"kind": "rtgcn"},
    "rtgcn_mixhop_gated": {"kind": "rtgcn"},
    "rtgcn_teleport": {"kind": "rtgcn"},
    "rtgcn_teleport_adaptive": {"kind": "rtgcn"},
    "rtgcn_jk": {"kind": "rtgcn"},
    "rtgcn_relational": {"kind": "rtgcn"},
}


def graph_density(prop: torch.Tensor) -> float:
    if prop.ndim == 2:
        dense = (prop.abs() > 0).float()
    elif prop.ndim == 3:
        dense = (prop.abs() > 0).any(dim=0).float()
    else:
        raise ValueError(f"Unsupported graph tensor shape: {tuple(prop.shape)}")
    n = dense.shape[0]
    return float((dense.sum() - dense.diag().sum()) / max(1, n * (n - 1)))


def summarize_pred_scores(pred: torch.Tensor, mask: torch.Tensor, top_k: int, broad_top_k: int) -> torch.Tensor:
    valid = pred[mask]
    if valid.numel() == 0:
        return torch.zeros(8, dtype=pred.dtype, device=pred.device)
    sorted_valid = torch.sort(valid, descending=True).values
    top_n = min(max(1, top_k), sorted_valid.numel())
    if broad_top_k > 0:
        broad_n = min(broad_top_k, sorted_valid.numel())
    else:
        broad_n = sorted_valid.numel()
    std = valid.std(unbiased=False) if valid.numel() > 1 else torch.zeros((), dtype=pred.dtype, device=pred.device)
    return torch.stack(
        [
            valid.mean(),
            std,
            valid.max(),
            valid.min(),
            sorted_valid[:top_n].mean(),
            sorted_valid[:broad_n].mean(),
            (valid > 0).float().mean(),
            valid.abs().mean(),
        ]
    )


def summarize_market_context(x_seq: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = x_seq[mask]
    if valid.numel() == 0:
        feature_dim = x_seq.shape[-1]
        return torch.zeros(3 * feature_dim, dtype=x_seq.dtype, device=x_seq.device)
    latest = valid[:, -1, :]
    earliest = valid[:, 0, :]
    std = latest.std(dim=0, unbiased=False) if latest.shape[0] > 1 else torch.zeros_like(latest[0])
    delta = latest.mean(dim=0) - earliest.mean(dim=0)
    return torch.cat([latest.mean(dim=0), std, delta], dim=0)


def select_portfolio_indices_with_policy(
    pred_scores: np.ndarray,
    top_k: int,
    broad_top_k: int,
    positive_only: bool,
    regime_prob: float,
    cash_threshold: float,
    broad_threshold: float,
) -> tuple[np.ndarray, str]:
    if pred_scores.size == 0 or regime_prob < cash_threshold:
        return np.array([], dtype=np.int64), "cash"

    if regime_prob < broad_threshold:
        ranked = np.argsort(pred_scores)[::-1]
        if positive_only:
            ranked = ranked[pred_scores[ranked] > 0.0]
        if broad_top_k > 0:
            ranked = ranked[: min(broad_top_k, len(ranked))]
        return ranked.astype(np.int64, copy=False), ("broad" if ranked.size > 0 else "cash")

    selected = tpl.select_portfolio_indices(pred_scores, top_k=top_k, positive_only=positive_only)
    return selected, ("concentrated" if selected.size > 0 else "cash")


class RegimeAwareRTGCN(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        hidden_dim: int,
        dropout: float,
        feature_dim: int,
        top_k: int,
        broad_top_k: int,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.top_k = top_k
        self.broad_top_k = broad_top_k
        gate_in_dim = 8 + 3 * feature_dim
        self.market_head = nn.Sequential(
            nn.Linear(gate_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        pred, _, density = self.base_model(x_seq, static_prop)  # type: ignore[misc]
        pred_summary = summarize_pred_scores(pred, mask=mask, top_k=self.top_k, broad_top_k=self.broad_top_k)
        context_summary = summarize_market_context(x_seq, mask=mask)
        market_logit = self.market_head(torch.cat([pred_summary, context_summary], dim=0)).squeeze(-1)
        return pred, market_logit, density


class TemporalGraphGatedLayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.msg_lin = nn.Linear(3 * dim, dim)
        self.out_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        # h_seq: [N,L,D], prop: [N,N]
        h_time_major = h_seq.permute(1, 0, 2)  # [L,N,D]
        agg = torch.matmul(prop.unsqueeze(0), h_time_major)
        delta = agg - h_time_major
        z = torch.cat([h_time_major, agg, delta], dim=-1)
        z = F.gelu(self.msg_lin(z))
        z = F.dropout(z, p=self.dropout, training=self.training)
        z = self.out_lin(z)
        out = self.norm(h_time_major + z)
        return out.permute(1, 0, 2)


class TemporalGraphMixHopLayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.lin = nn.Linear(3 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        h_time_major = h_seq.permute(1, 0, 2)
        hop1 = torch.matmul(prop.unsqueeze(0), h_time_major)
        hop2 = torch.matmul(prop.unsqueeze(0), hop1)
        z = torch.cat([h_time_major, hop1, hop2], dim=-1)
        z = F.gelu(self.lin(z))
        z = F.dropout(z, p=self.dropout, training=self.training)
        out = self.norm(h_time_major + z)
        return out.permute(1, 0, 2)


class RTGCNGatedModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalGraphGatedLayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        raw_seq = self.in_proj(x_seq)
        graph_seq = raw_seq
        for layer in self.graph_layers:
            graph_seq = layer(graph_seq, static_prop)
        gate = self.fuse_gate(torch.cat([raw_seq, graph_seq], dim=-1))
        fused = gate * raw_seq + (1.0 - gate) * graph_seq
        h = self.temporal(fused)
        pred = self.head(h).squeeze(-1)
        density = graph_density(static_prop)
        return pred, None, density


class RTGCNMixHopModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalGraphMixHopLayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h_seq = self.in_proj(x_seq)
        for layer in self.graph_layers:
            h_seq = layer(h_seq, static_prop)
        h = self.temporal(h_seq)
        pred = self.head(h).squeeze(-1)
        density = graph_density(static_prop)
        return pred, None, density


class RTGCNMixHopGatedModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalGraphMixHopLayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        raw_seq = self.in_proj(x_seq)
        graph_seq = raw_seq
        for layer in self.graph_layers:
            graph_seq = layer(graph_seq, static_prop)
        gate = self.fuse_gate(torch.cat([raw_seq, graph_seq], dim=-1))
        fused = gate * raw_seq + (1.0 - gate) * graph_seq
        h = self.temporal(fused)
        pred = self.head(h).squeeze(-1)
        return pred, None, graph_density(static_prop)


class RTGCNTeleportModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
        teleport: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [tpl.TemporalGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.teleport = teleport
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        raw_seq = self.in_proj(x_seq)
        h_seq = raw_seq
        for layer in self.graph_layers:
            h_seq = layer(h_seq, static_prop)
            h_seq = self.teleport * raw_seq + (1.0 - self.teleport) * h_seq
        h = self.temporal(h_seq)
        pred = self.head(h).squeeze(-1)
        density = graph_density(static_prop)
        return pred, None, density


class RTGCNAdaptiveTeleportModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
        teleport_init: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [tpl.TemporalGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        init_logit = math.log(teleport_init / (1.0 - teleport_init))
        self.teleport_logits = nn.Parameter(torch.full((graph_layers,), init_logit))
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        raw_seq = self.in_proj(x_seq)
        h_seq = raw_seq
        for idx, layer in enumerate(self.graph_layers):
            h_seq = layer(h_seq, static_prop)
            teleport = torch.sigmoid(self.teleport_logits[idx]).view(1, 1, 1)
            h_seq = teleport * raw_seq + (1.0 - teleport) * h_seq
        h = self.temporal(h_seq)
        pred = self.head(h).squeeze(-1)
        return pred, None, graph_density(static_prop)


class RTGCNJKModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [tpl.TemporalGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h_seq = self.in_proj(x_seq)
        states = [h_seq]
        for layer in self.graph_layers:
            h_seq = layer(h_seq, static_prop)
            states.append(h_seq)
        h = self.temporal(torch.stack(states, dim=0).mean(dim=0))
        pred = self.head(h).squeeze(-1)
        density = graph_density(static_prop)
        return pred, None, density


class TemporalRelGraphConvLayer(nn.Module):
    def __init__(self, dim: int, relation_names: tuple[str, ...], dropout: float) -> None:
        super().__init__()
        self.relation_names = relation_names
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleDict({name: nn.Linear(dim, dim) for name in relation_names})
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, relation_props: torch.Tensor) -> torch.Tensor:
        h_time_major = h_seq.permute(1, 0, 2)
        msg = self.self_lin(h_time_major)
        for idx, name in enumerate(self.relation_names):
            agg = torch.matmul(relation_props[idx].unsqueeze(0), h_time_major)
            msg = msg + self.rel_lins[name](agg)
        msg = msg / float(len(self.relation_names) + 1)
        msg = F.gelu(msg)
        msg = F.dropout(msg, p=self.dropout, training=self.training)
        out = self.norm(h_time_major + msg)
        return out.permute(1, 0, 2)


class RTGCNRelationalModel(nn.Module):
    def __init__(
        self,
        temporal_encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
        graph_layers: int,
        relation_names: tuple[str, ...],
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalRelGraphConvLayer(hidden_dim, relation_names=relation_names, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = tpl.TemporalEncoder(
            encoder_type=temporal_encoder_type,
            feature_dim=hidden_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, relation_props: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h_seq = self.in_proj(x_seq)
        for layer in self.graph_layers:
            h_seq = layer(h_seq, relation_props)
        h = self.temporal(h_seq)
        pred = self.head(h).squeeze(-1)
        return pred, None, graph_density(relation_props)


def build_model(
    paradigm: str,
    temporal_encoder: str,
    feature_dim: int,
    hidden_dim: int,
    lookback: int,
    dropout: float,
    tcn_levels: int,
    tcn_kernel_size: int,
    transformer_heads: int,
    transformer_layers: int,
    transformer_ff_dim: int,
    gnn_layers: int,
    relation_names: tuple[str, ...] | None = None,
) -> nn.Module:
    if paradigm == "no_graph_temporal":
        encoder = tpl.TemporalEncoder(
            encoder_type=temporal_encoder,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
        )
        return tpl.NoGraphTemporalModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout)
    if paradigm == "rtgcn_static":
        return tpl.RTGCNStaticModel(
            temporal_encoder_type=temporal_encoder,
            feature_dim=feature_dim,
            hidden_dim=hidden_dim,
            lookback=lookback,
            dropout=dropout,
            tcn_levels=tcn_levels,
            tcn_kernel_size=tcn_kernel_size,
            transformer_heads=transformer_heads,
            transformer_layers=transformer_layers,
            transformer_ff_dim=transformer_ff_dim,
            graph_layers=gnn_layers,
        )
    cls_map = {
        "rtgcn_gated": RTGCNGatedModel,
        "rtgcn_mixhop": RTGCNMixHopModel,
        "rtgcn_mixhop_gated": RTGCNMixHopGatedModel,
        "rtgcn_teleport": RTGCNTeleportModel,
        "rtgcn_teleport_adaptive": RTGCNAdaptiveTeleportModel,
        "rtgcn_jk": RTGCNJKModel,
        "rtgcn_relational": RTGCNRelationalModel,
    }
    cls = cls_map.get(paradigm)
    if cls is None:
        raise ValueError(f"Unsupported paradigm: {paradigm}")
    kwargs = {
        "temporal_encoder_type": temporal_encoder,
        "feature_dim": feature_dim,
        "hidden_dim": hidden_dim,
        "lookback": lookback,
        "dropout": dropout,
        "tcn_levels": tcn_levels,
        "tcn_kernel_size": tcn_kernel_size,
        "transformer_heads": transformer_heads,
        "transformer_layers": transformer_layers,
        "transformer_ff_dim": transformer_ff_dim,
        "graph_layers": gnn_layers,
    }
    if paradigm == "rtgcn_relational":
        if not relation_names:
            raise ValueError("rtgcn_relational requires relation_names")
        kwargs["relation_names"] = relation_names
    return cls(**kwargs)


def run_model_day(
    model: nn.Module,
    paradigm: str,
    x: torch.Tensor,
    static_prop: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, float]:
    if isinstance(model, RegimeAwareRTGCN):
        pred, market_logit, density = model(x, static_prop, mask)
        return pred, market_logit, density
    pred, _, density = model(x, static_prop)  # type: ignore[misc]
    return pred, None, density


def evaluate(
    model: nn.Module,
    paradigm: str,
    md: tpl.MarketData,
    indices: np.ndarray,
    lookback: int,
    top_k: int,
    positive_only: bool,
    alpha: float,
    num_pairs: int,
    device: torch.device,
    static_prop: torch.Tensor,
    market_gate_threshold: float,
    cash_threshold: float,
    broad_threshold: float,
    broad_top_k: int,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    mses: list[float] = []
    day_returns: list[float] = []
    day_ic: list[float] = []
    day_turnover: list[float] = []
    day_density: list[float] = []
    day_dates: list[str] = []
    day_diracc: list[float] = []
    day_gate_prob: list[float] = []
    day_selected_count: list[int] = []
    day_regime_state: list[str] = []
    gate_hits: list[float] = []
    prev_selected: set[int] | None = None

    with torch.no_grad():
        for t_idx in indices:
            x_np = tpl.build_sequence(md.features, int(t_idx), lookback)
            y_np = md.returns[int(t_idx)]
            m_np = md.return_mask[int(t_idx)]
            if m_np.sum() < 2:
                continue

            x = torch.tensor(x_np, dtype=torch.float32, device=device)
            y = torch.tensor(y_np, dtype=torch.float32, device=device)
            m = torch.tensor(m_np, dtype=torch.bool, device=device)

            pred, market_logit, density = run_model_day(model=model, paradigm=paradigm, x=x, static_prop=static_prop, mask=m)
            mse = ((pred[m] - y[m]) ** 2).mean()
            hinge = tpl.pairwise_hinge(pred, y, m, num_pairs=num_pairs)
            loss = mse + alpha * hinge
            losses.append(float(loss.item()))
            mses.append(float(mse.item()))
            day_density.append(float(density))

            p = pred[m].detach().cpu().numpy()
            yy = y[m].detach().cpu().numpy()
            day_diracc.append(float((np.sign(p) == np.sign(yy)).mean()))

            regime_prob = 1.0
            if market_logit is not None:
                regime_prob = float(torch.sigmoid(market_logit).item())
                market_target = float(y[m].mean().item() > market_gate_threshold)
                gate_hits.append(float((regime_prob >= 0.5) == bool(market_target)))

            local_idx, regime_state = select_portfolio_indices_with_policy(
                p,
                top_k=top_k,
                broad_top_k=broad_top_k,
                positive_only=positive_only,
                regime_prob=regime_prob,
                cash_threshold=cash_threshold,
                broad_threshold=broad_threshold,
            )
            valid_global = np.flatnonzero(m_np)
            selected = {int(valid_global[i]) for i in local_idx}
            if local_idx.size > 0:
                day_returns.append(float(np.mean(yy[local_idx])))
            else:
                day_returns.append(0.0)
            ic = tpl.spearman_ic(p, yy)
            day_ic.append(float(ic) if not np.isnan(ic) else float("nan"))
            day_turnover.append(tpl.compute_turnover(prev_selected, selected))
            prev_selected = selected
            day_dates.append(str(md.dates[int(t_idx)].date()))
            day_gate_prob.append(regime_prob)
            day_selected_count.append(int(local_idx.size))
            day_regime_state.append(regime_state)

    dr = np.array(day_returns, dtype=np.float64)
    ic_arr = np.array([x for x in day_ic if not np.isnan(x)], dtype=np.float64)
    ic_mean = float(np.mean(ic_arr)) if ic_arr.size > 0 else 0.0
    ic_std = float(np.std(ic_arr, ddof=1)) if ic_arr.size > 1 else 0.0
    icir = float(ic_mean / ic_std) if ic_std > 1e-12 else 0.0
    avg_selected_count = float(np.mean(day_selected_count)) if day_selected_count else 0.0
    cash_days = int(sum(1 for state in day_regime_state if state == "cash"))
    broad_days = int(sum(1 for state in day_regime_state if state == "broad"))
    concentrated_days = int(sum(1 for state in day_regime_state if state == "concentrated"))
    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "mse": float(np.mean(mses)) if mses else 0.0,
        "annualized_irr": tpl.annualized_irr(dr),
        "sharpe_ratio": tpl.sharpe_ratio(dr),
        "ic": ic_mean,
        "icir": icir,
        "directional_accuracy": float(np.mean(day_diracc)) if day_diracc else 0.0,
        "turnover": float(np.mean(day_turnover)) if day_turnover else 0.0,
        "edge_density": float(np.mean(day_density)) if day_density else 0.0,
        "gate_accuracy": float(np.mean(gate_hits)) if gate_hits else float("nan"),
        "invested_fraction": float(np.mean([count > 0 for count in day_selected_count])) if day_selected_count else 0.0,
        "avg_selected_count": avg_selected_count,
        "cash_days": cash_days,
        "broad_days": broad_days,
        "concentrated_days": concentrated_days,
        "num_days": int(len(day_returns)),
        "dates": day_dates,
        "daily_returns": day_returns,
        "daily_ic": day_ic,
        "daily_turnover": day_turnover,
        "daily_density": day_density,
        "daily_gate_prob": day_gate_prob,
        "daily_selected_count": day_selected_count,
        "daily_regime_state": day_regime_state,
    }


def train_one(
    md: tpl.MarketData,
    paradigm: str,
    temporal_encoder: str,
    lookback: int,
    hidden_dim: int,
    gnn_layers: int,
    dropout: float,
    alpha: float,
    num_pairs: int,
    max_lr: float,
    epochs: int,
    patience: int,
    top_k: int,
    positive_only: bool,
    tcn_levels: int,
    tcn_kernel_size: int,
    transformer_heads: int,
    transformer_layers: int,
    transformer_ff_dim: int,
    device: torch.device,
    market_gate_weight: float,
    market_gate_threshold: float,
    cash_threshold: float,
    broad_threshold: float,
    broad_top_k: int,
) -> tuple[nn.Module, dict[str, Any]]:
    if paradigm == "rtgcn_relational":
        if md.relation_props is None or not md.relation_prop_names:
            raise RuntimeError("Relation-aware RTGCN requested but relation_props were not loaded.")
        graph_prop_np = md.relation_props
        relation_names = md.relation_prop_names
    else:
        graph_prop_np = md.static_prop
        relation_names = None
    base_model = build_model(
        paradigm=paradigm,
        temporal_encoder=temporal_encoder,
        feature_dim=md.features.shape[2],
        hidden_dim=hidden_dim,
        lookback=lookback,
        dropout=dropout,
        tcn_levels=tcn_levels,
        tcn_kernel_size=tcn_kernel_size,
        transformer_heads=transformer_heads,
        transformer_layers=transformer_layers,
        transformer_ff_dim=transformer_ff_dim,
        gnn_layers=gnn_layers,
        relation_names=relation_names,
    )
    if market_gate_weight > 0.0:
        model = RegimeAwareRTGCN(
            base_model=base_model,
            hidden_dim=hidden_dim,
            dropout=dropout,
            feature_dim=md.features.shape[2],
            top_k=top_k,
            broad_top_k=broad_top_k,
        ).to(device)
    else:
        model = base_model.to(device)

    static_prop = torch.tensor(graph_prop_np, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=max(1, len(md.train_indices)),
    )

    best_state = None
    best_snapshot: dict[str, float] | None = None
    history: list[dict[str, Any]] = []
    no_improve = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_days = md.train_indices.copy()
        np.random.shuffle(train_days)
        losses: list[float] = []

        for t_idx in train_days:
            x_np = tpl.build_sequence(md.features, int(t_idx), lookback)
            y_np = md.returns[int(t_idx)]
            m_np = md.return_mask[int(t_idx)]
            if m_np.sum() < 2:
                scheduler.step()
                continue

            x = torch.tensor(x_np, dtype=torch.float32, device=device)
            y = torch.tensor(y_np, dtype=torch.float32, device=device)
            m = torch.tensor(m_np, dtype=torch.bool, device=device)

            optimizer.zero_grad()
            pred, market_logit, _ = run_model_day(model=model, paradigm=paradigm, x=x, static_prop=static_prop, mask=m)
            mse = ((pred[m] - y[m]) ** 2).mean()
            hinge = tpl.pairwise_hinge(pred, y, m, num_pairs=num_pairs)
            loss = mse + alpha * hinge
            if market_logit is not None:
                market_target = torch.tensor(
                    float(y[m].mean().item() > market_gate_threshold),
                    dtype=torch.float32,
                    device=device,
                )
                gate_loss = F.binary_cross_entropy_with_logits(market_logit.float(), market_target)
                loss = loss + market_gate_weight * gate_loss
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.item()))

        val = evaluate(
            model=model,
            paradigm=paradigm,
            md=md,
            indices=md.valid_indices,
            lookback=lookback,
            top_k=top_k,
            positive_only=positive_only,
            alpha=alpha,
            num_pairs=num_pairs,
            device=device,
            static_prop=static_prop,
            market_gate_threshold=market_gate_threshold,
            cash_threshold=cash_threshold,
            broad_threshold=broad_threshold,
            broad_top_k=broad_top_k,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "val_loss": val["loss"],
            "val_irr": val["annualized_irr"],
            "val_sr": val["sharpe_ratio"],
            "val_ic": val["ic"],
            "val_icir": val["icir"],
            "val_turnover": val["turnover"],
            "val_edge_density": val["edge_density"],
            "seconds": float(time.time() - t0),
        }
        history.append(row)
        print(
            f"[train][{md.market}][{paradigm}][{temporal_encoder}] epoch={epoch} "
            f"train_loss={row['train_loss']:.6f} val_sr={row['val_sr']:.4f} "
            f"val_irr={row['val_irr']:.4f} val_loss={row['val_loss']:.6f}"
        )
        if tpl.better_by_val(
            {"val_sr": row["val_sr"], "val_irr": row["val_irr"], "val_loss": row["val_loss"]},
            best_snapshot,
        ):
            best_snapshot = {"val_sr": row["val_sr"], "val_irr": row["val_irr"], "val_loss": row["val_loss"]}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"[train][{md.market}][{paradigm}] early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RT-GCN variants against the no-graph baseline.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/us_parity"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/us_plan_ladder_rtgcn_variants"))
    parser.add_argument("--markets", type=str, default="US_NASDAQ,US_NYSE")
    parser.add_argument(
        "--paradigms",
        type=str,
        default="no_graph_temporal,rtgcn_static,rtgcn_gated,rtgcn_mixhop,rtgcn_mixhop_gated,rtgcn_teleport,rtgcn_teleport_adaptive,rtgcn_jk,rtgcn_relational",
    )
    parser.add_argument("--seeds", type=str, default="2023,2024")
    parser.add_argument("--temporal-encoder", type=str, default="tcn", choices=["gru", "tcn", "transformer"])
    parser.add_argument("--static-graph-source", type=str, default="correlation", choices=["none", "correlation", "relation"])
    parser.add_argument("--graph-variant", type=str, default="dtw")
    parser.add_argument("--relation-base-variants", type=str, default="industry,wiki,dtw")
    parser.add_argument("--lookback", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--num-pairs", type=int, default=512)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--portfolio-top-k", type=int, default=5)
    parser.add_argument(
        "--positive-only-portfolio",
        action="store_true",
        help="Select up to top-k stocks only when predicted next-day return is positive; otherwise hold cash.",
    )
    parser.add_argument("--market-gate-weight", type=float, default=0.0)
    parser.add_argument(
        "--market-gate-threshold",
        type=float,
        default=0.0,
        help="Target threshold for the equal-weight market return used by the gate head.",
    )
    parser.add_argument(
        "--cash-threshold",
        type=float,
        default=0.50,
        help="Hold cash when gate probability is below this value.",
    )
    parser.add_argument(
        "--broad-threshold",
        type=float,
        default=0.65,
        help="Use broad equal-weight-style allocation between cash-threshold and this value.",
    )
    parser.add_argument(
        "--broad-top-k",
        type=int,
        default=0,
        help="Number of names to hold in broad mode. Use 0 for the full valid universe.",
    )
    parser.add_argument("--corr-threshold", type=float, default=0.30)
    parser.add_argument("--corr-top-k", type=int, default=20)
    parser.add_argument("--corr-min-overlap", type=int, default=20)
    parser.add_argument("--tcn-levels", type=int, default=3)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=1)
    parser.add_argument("--transformer-ff-dim", type=int, default=128)
    parser.add_argument("--max-symbols", type=int, default=48)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--no-standardize", action="store_true")
    args = parser.parse_args()

    paradigms = [p.strip() for p in args.paradigms.split(",") if p.strip()]
    for paradigm in paradigms:
        if paradigm not in PARADIGM_SPECS:
            raise ValueError(f"Unsupported paradigm: {paradigm}")
    seeds = tpl.parse_int_list(args.seeds)
    markets = tpl.parse_str_list(args.markets)
    relation_base_variants = tpl.parse_str_list(args.relation_base_variants)
    if args.broad_threshold < args.cash_threshold:
        raise ValueError("--broad-threshold must be greater than or equal to --cash-threshold")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = tpl.choose_device(args.device)
    print(f"Using device: {device}")

    metrics_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    t_start = time.time()

    for market in markets:
        md = tpl.build_market_data(
            market=market,
            data_dir=args.data_dir,
            lookback=args.lookback,
            static_graph_source=args.static_graph_source,
            graph_variant=args.graph_variant,
            max_symbols=args.max_symbols,
            corr_threshold=args.corr_threshold,
            corr_top_k=args.corr_top_k,
            corr_min_overlap=args.corr_min_overlap,
            relation_base_variants=relation_base_variants if "rtgcn_relational" in paradigms else None,
        )
        if not args.no_standardize:
            tpl.apply_train_standardization(md)
        print(
            f"[data][{market}] symbols={len(md.symbols)} train/valid/test="
            f"{len(md.train_indices)}/{len(md.valid_indices)}/{len(md.test_indices)}"
        )
        for seed in seeds:
            tpl.set_seed(seed)
            for paradigm in paradigms:
                print(f"\n[run] market={market} seed={seed} paradigm={paradigm} encoder={args.temporal_encoder}")
                model, meta = train_one(
                    md=md,
                    paradigm=paradigm,
                    temporal_encoder=args.temporal_encoder,
                    lookback=args.lookback,
                    hidden_dim=args.hidden_dim,
                    gnn_layers=args.gnn_layers,
                    dropout=args.dropout,
                    alpha=args.alpha,
                    num_pairs=args.num_pairs,
                    max_lr=args.max_lr,
                    epochs=args.epochs,
                    patience=args.patience,
                    top_k=args.portfolio_top_k,
                    positive_only=args.positive_only_portfolio,
                    tcn_levels=args.tcn_levels,
                    tcn_kernel_size=args.tcn_kernel_size,
                    transformer_heads=args.transformer_heads,
                    transformer_layers=args.transformer_layers,
                    transformer_ff_dim=args.transformer_ff_dim,
                    device=device,
                    market_gate_weight=args.market_gate_weight,
                    market_gate_threshold=args.market_gate_threshold,
                    cash_threshold=args.cash_threshold,
                    broad_threshold=args.broad_threshold,
                    broad_top_k=args.broad_top_k,
                )
                graph_prop_np = md.relation_props if paradigm == "rtgcn_relational" else md.static_prop
                if graph_prop_np is None:
                    raise RuntimeError(f"Missing graph tensor for paradigm={paradigm}")
                static_prop = torch.tensor(graph_prop_np, dtype=torch.float32, device=device)
                test = evaluate(
                    model=model,
                    paradigm=paradigm,
                    md=md,
                    indices=md.test_indices,
                    lookback=args.lookback,
                    top_k=args.portfolio_top_k,
                    positive_only=args.positive_only_portfolio,
                    alpha=args.alpha,
                    num_pairs=args.num_pairs,
                    device=device,
                    static_prop=static_prop,
                    market_gate_threshold=args.market_gate_threshold,
                    cash_threshold=args.cash_threshold,
                    broad_threshold=args.broad_threshold,
                    broad_top_k=args.broad_top_k,
                )
                metrics_rows.append(
                    {
                        "market": market,
                        "seed": seed,
                        "paradigm": paradigm,
                        "temporal_encoder": args.temporal_encoder,
                        "static_graph_source": args.static_graph_source,
                        "graph_variant": args.graph_variant,
                        "annualized_irr": test["annualized_irr"],
                        "sharpe_ratio": test["sharpe_ratio"],
                        "ic": test["ic"],
                        "icir": test["icir"],
                        "mse": test["mse"],
                        "directional_accuracy": test["directional_accuracy"],
                        "turnover": test["turnover"],
                        "edge_density": test["edge_density"],
                        "gate_accuracy": test["gate_accuracy"],
                        "invested_fraction": test["invested_fraction"],
                        "avg_selected_count": test["avg_selected_count"],
                        "cash_days": test["cash_days"],
                        "broad_days": test["broad_days"],
                        "concentrated_days": test["concentrated_days"],
                        "num_test_days": test["num_days"],
                        "lookback": args.lookback,
                        "hidden_dim": args.hidden_dim,
                        "alpha": args.alpha,
                        "epochs": args.epochs,
                        "portfolio_top_k": args.portfolio_top_k,
                        "positive_only_portfolio": args.positive_only_portfolio,
                        "market_gate_weight": args.market_gate_weight,
                        "cash_threshold": args.cash_threshold,
                        "broad_threshold": args.broad_threshold,
                        "broad_top_k": args.broad_top_k,
                    }
                )
                for h in meta["history"]:
                    history_rows.append(
                        {
                            "market": market,
                            "seed": seed,
                            "paradigm": paradigm,
                            "temporal_encoder": args.temporal_encoder,
                            **h,
                        }
                    )
                for i, d in enumerate(test["dates"]):
                    daily_rows.append(
                        {
                            "market": market,
                            "seed": seed,
                            "paradigm": paradigm,
                            "date": d,
                            "portfolio_return_1d": test["daily_returns"][i] if i < len(test["daily_returns"]) else float("nan"),
                            "ic": test["daily_ic"][i] if i < len(test["daily_ic"]) else float("nan"),
                            "turnover": test["daily_turnover"][i] if i < len(test["daily_turnover"]) else float("nan"),
                            "edge_density": test["daily_density"][i] if i < len(test["daily_density"]) else float("nan"),
                            "gate_prob": test["daily_gate_prob"][i] if i < len(test["daily_gate_prob"]) else float("nan"),
                            "selected_count": test["daily_selected_count"][i] if i < len(test["daily_selected_count"]) else 0,
                            "regime_state": test["daily_regime_state"][i] if i < len(test["daily_regime_state"]) else "",
                        }
                    )

    metrics_df = pd.DataFrame(metrics_rows)
    history_df = pd.DataFrame(history_rows)
    daily_df = pd.DataFrame(daily_rows)
    metrics_df.to_csv(args.out_dir / "metrics.csv", index=False)
    history_df.to_csv(args.out_dir / "training_history.csv", index=False)
    daily_df.to_csv(args.out_dir / "daily_metrics.csv", index=False)

    if not metrics_df.empty:
        agg = (
            metrics_df.groupby(["market", "paradigm"])
            .agg(
                annualized_irr_mean=("annualized_irr", "mean"),
                annualized_irr_std=("annualized_irr", "std"),
                sharpe_ratio_mean=("sharpe_ratio", "mean"),
                sharpe_ratio_std=("sharpe_ratio", "std"),
                ic_mean=("ic", "mean"),
                ic_std=("ic", "std"),
                icir_mean=("icir", "mean"),
                icir_std=("icir", "std"),
                directional_accuracy_mean=("directional_accuracy", "mean"),
                directional_accuracy_std=("directional_accuracy", "std"),
                turnover_mean=("turnover", "mean"),
                turnover_std=("turnover", "std"),
                edge_density_mean=("edge_density", "mean"),
                edge_density_std=("edge_density", "std"),
                gate_accuracy_mean=("gate_accuracy", "mean"),
                gate_accuracy_std=("gate_accuracy", "std"),
                invested_fraction_mean=("invested_fraction", "mean"),
                invested_fraction_std=("invested_fraction", "std"),
                avg_selected_count_mean=("avg_selected_count", "mean"),
                avg_selected_count_std=("avg_selected_count", "std"),
                cash_days_mean=("cash_days", "mean"),
                broad_days_mean=("broad_days", "mean"),
                concentrated_days_mean=("concentrated_days", "mean"),
                runs=("seed", "count"),
            )
            .reset_index()
        )
        agg.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    summary = {
        "config": {
            "markets": markets,
            "seeds": seeds,
            "paradigms": paradigms,
            "temporal_encoder": args.temporal_encoder,
            "static_graph_source": args.static_graph_source,
            "graph_variant": args.graph_variant,
            "relation_base_variants": relation_base_variants if "rtgcn_relational" in paradigms else [],
            "lookback": args.lookback,
            "hidden_dim": args.hidden_dim,
            "gnn_layers": args.gnn_layers,
            "dropout": args.dropout,
            "alpha": args.alpha,
            "num_pairs": args.num_pairs,
            "max_lr": args.max_lr,
            "epochs": args.epochs,
            "patience": args.patience,
            "portfolio_top_k": args.portfolio_top_k,
            "positive_only_portfolio": args.positive_only_portfolio,
            "market_gate_weight": args.market_gate_weight,
            "market_gate_threshold": args.market_gate_threshold,
            "cash_threshold": args.cash_threshold,
            "broad_threshold": args.broad_threshold,
            "broad_top_k": args.broad_top_k,
            "corr_threshold": args.corr_threshold,
            "corr_top_k": args.corr_top_k,
            "corr_min_overlap": args.corr_min_overlap,
            "tcn_levels": args.tcn_levels,
            "tcn_kernel_size": args.tcn_kernel_size,
            "transformer_heads": args.transformer_heads,
            "transformer_layers": args.transformer_layers,
            "transformer_ff_dim": args.transformer_ff_dim,
            "max_symbols": args.max_symbols,
            "device": str(device),
            "standardized": not args.no_standardize,
        },
        "rows": int(len(metrics_df)),
        "elapsed_seconds": float(time.time() - t_start),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Saved RT-GCN variant experiment to", args.out_dir)


if __name__ == "__main__":
    main()
