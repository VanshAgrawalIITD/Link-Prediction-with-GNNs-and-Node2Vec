#!/usr/bin/env python3
"""Plan-ladder runner for stock ranking on US parity data.

Implements a laptop-friendly progression:
1) no_graph_temporal: temporal encoder only
2) static_graph_sage: temporal encoder + static GraphSAGE-style propagation
3) rtgcn_static: static graph propagation per day, then temporal encoding
4) learned_sparse_topk: temporal encoder + learned sparse top-k attention graph
5) learned_sparse_topk_memory: same as (4) with EMA smoothing of edge logits

Outputs:
- metrics.csv (seed-level test metrics)
- training_history.csv (epoch-level train/valid snapshots)
- daily_metrics.csv (per-day test diagnostics)
- summary.json (run config and aggregate stats)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


PARADIGM_SPECS: dict[str, dict[str, Any]] = {
    "no_graph_temporal": {"kind": "no_graph", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "static_graph_sage": {"kind": "static_graph", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "rtgcn_static": {"kind": "graph_then_temporal", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "rtgcn_dynamic_relational": {"kind": "graph_then_temporal", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "hier_relational_rank": {"kind": "graph_then_temporal", "use_memory": False, "use_factors": True, "selection_score": "raw", "loss_mode": "mse_rank"},
    "learned_sparse_topk": {"kind": "learned_sparse", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "learned_sparse_topk_memory": {"kind": "learned_sparse", "use_memory": True, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "edge_predictor_topk": {"kind": "edge_predictor", "use_memory": False, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "edge_predictor_topk_memory": {"kind": "edge_predictor", "use_memory": True, "use_factors": False, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
    "learned_sparse_topk_memory_factors": {"kind": "learned_sparse", "use_memory": True, "use_factors": True, "selection_score": "uncertainty", "loss_mode": "heteroskedastic"},
}


def is_learned_kind(kind: str) -> bool:
    return kind in {"learned_sparse", "edge_predictor"}


def parse_str_list(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_paradigms(text: str) -> list[str]:
    out: list[str] = []
    for p in parse_str_list(text):
        if p not in PARADIGM_SPECS:
            supported = ",".join(sorted(PARADIGM_SPECS))
            raise ValueError(f"Unsupported paradigm '{p}'. Supported: {supported}")
        out.append(p)
    if not out:
        raise ValueError("No paradigms provided.")
    return out


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "mps":
        return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


class NullScheduler:
    def step(self) -> None:
        return None


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    scheduler_name: str,
    max_lr: float,
    epochs: int,
    steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LRScheduler | NullScheduler:
    if scheduler_name == "none":
        return NullScheduler()
    if scheduler_name == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=max(1, steps_per_epoch),
        )
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs * max(1, steps_per_epoch)),
        )
    raise ValueError(f"Unsupported scheduler={scheduler_name}")


def spearman_ic(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 3:
        return float("nan")
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    sx = xr.std()
    sy = yr.std()
    if sx <= 1e-12 or sy <= 1e-12:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])


def annualized_irr(daily_returns: np.ndarray) -> float:
    if daily_returns.size == 0:
        return 0.0
    cr = float(np.prod(1.0 + daily_returns) - 1.0)
    if cr <= -1.0:
        return -1.0
    return float((1.0 + cr) ** (252.0 / daily_returns.size) - 1.0)


def sharpe_ratio(daily_returns: np.ndarray) -> float:
    if daily_returns.size < 2:
        return 0.0
    mu = float(np.mean(daily_returns))
    sd = float(np.std(daily_returns, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float(mu / sd * math.sqrt(252.0))


def gaussian_nll(mu: torch.Tensor, target: torch.Tensor, sigma: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if mask.sum() == 0:
        return mu.new_zeros(())
    sigma_safe = sigma[mask].clamp_min(1e-8)
    scaled = (mu[mask] - target[mask]) / sigma_safe
    return 0.5 * (scaled.pow(2) + 2.0 * torch.log(sigma_safe)).mean()


def select_portfolio_indices(pred_scores: np.ndarray, top_k: int, positive_only: bool) -> np.ndarray:
    if top_k <= 0 or pred_scores.size == 0:
        return np.array([], dtype=np.int64)
    ranked = np.argsort(pred_scores)[::-1]
    if positive_only:
        ranked = ranked[pred_scores[ranked] > 0.0]
    return ranked[: min(top_k, len(ranked))].astype(np.int64, copy=False)


def select_confident_portfolio_indices(
    mu_scores: np.ndarray,
    sigma_scores: np.ndarray,
    top_k: int,
    positive_only: bool,
    signal_threshold: float,
) -> np.ndarray:
    if top_k <= 0 or mu_scores.size == 0:
        return np.array([], dtype=np.int64)
    sigma_scores = np.clip(sigma_scores, 1e-8, None)
    signal_scores = mu_scores / sigma_scores
    selected = np.flatnonzero(signal_scores > signal_threshold)
    if selected.size == 0:
        return np.array([], dtype=np.int64)
    if positive_only:
        selected = selected[mu_scores[selected] > 0.0]
    if selected.size == 0:
        return np.array([], dtype=np.int64)
    ranked = selected[np.argsort(signal_scores[selected])[::-1]]
    return ranked[: min(top_k, len(ranked))].astype(np.int64, copy=False)


def select_portfolio_by_mode(
    pred_scores: np.ndarray,
    sigma_scores: np.ndarray,
    top_k: int,
    positive_only: bool,
    signal_threshold: float,
    selection_score: str,
) -> tuple[np.ndarray, np.ndarray]:
    if selection_score == "raw":
        selected = np.flatnonzero(pred_scores > signal_threshold)
        if positive_only:
            selected = selected[pred_scores[selected] > 0.0]
        if selected.size == 0:
            return np.array([], dtype=np.int64), pred_scores
        ranked = selected[np.argsort(pred_scores[selected])[::-1]]
        return ranked[: min(top_k, len(ranked))].astype(np.int64, copy=False), pred_scores
    local_idx = select_confident_portfolio_indices(
        pred_scores,
        sigma_scores,
        top_k=top_k,
        positive_only=positive_only,
        signal_threshold=signal_threshold,
    )
    sigma_scores = np.clip(sigma_scores, 1e-8, None)
    return local_idx, pred_scores / sigma_scores


def compute_prediction_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigma: torch.Tensor,
    mask: torch.Tensor,
    loss_mode: str,
    alpha: float,
    num_pairs: int,
) -> torch.Tensor:
    if loss_mode == "mse_rank":
        point = ((pred[mask] - target[mask]) ** 2).mean() if mask.sum() > 0 else pred.new_zeros(())
    else:
        point = gaussian_nll(pred, target, sigma, mask)
    hinge = pairwise_hinge(pred, target, mask, num_pairs=num_pairs)
    return point + alpha * hinge


def compute_turnover(prev_selected: set[int] | None, selected: set[int]) -> float:
    if prev_selected is None:
        return 0.0
    denom = max(1, len(prev_selected), len(selected))
    overlap = len(prev_selected & selected)
    return float(1.0 - overlap / denom)


def normalize_adjacency_dense_np(adj: np.ndarray) -> np.ndarray:
    out = adj.astype(np.float32, copy=True)
    np.fill_diagonal(out, out.diagonal() + 1.0)
    deg = np.abs(out).sum(axis=1)
    deg = np.where(deg > 0.0, deg, 1.0)
    inv_sqrt = np.power(deg, -0.5, dtype=np.float32)
    return (inv_sqrt[:, None] * out) * inv_sqrt[None, :]


def topk_sparsify_adjacency_np(adj: np.ndarray, top_k: int) -> np.ndarray:
    if top_k <= 0:
        return adj.astype(np.float32, copy=True)
    n = adj.shape[0]
    if n <= 1:
        return adj.astype(np.float32, copy=True)
    sparse = np.zeros_like(adj, dtype=np.float32)
    k = min(top_k, n - 1)
    abs_adj = np.abs(adj)
    for i in range(n):
        row = abs_adj[i].copy()
        row[i] = 0.0
        nz = np.flatnonzero(row > 0.0)
        if nz.size == 0:
            continue
        if nz.size > k:
            keep = nz[np.argpartition(row[nz], -k)[-k:]]
        else:
            keep = nz
        sparse[i, keep] = adj[i, keep]
    sparse = np.maximum(sparse, sparse.T)
    np.fill_diagonal(sparse, 0.0)
    return sparse.astype(np.float32, copy=False)


def normalize_adjacency_sparse_torch(adj: np.ndarray, device: torch.device) -> torch.Tensor:
    out = adj.astype(np.float32, copy=True)
    np.fill_diagonal(out, out.diagonal() + 1.0)
    deg = np.abs(out).sum(axis=1)
    deg = np.where(deg > 0.0, deg, 1.0)
    inv_sqrt = np.power(deg, -0.5, dtype=np.float32)
    rows, cols = np.nonzero(out)
    vals = out[rows, cols] * inv_sqrt[rows] * inv_sqrt[cols]
    indices = torch.tensor(np.vstack([rows, cols]), dtype=torch.long, device=device)
    values = torch.tensor(vals, dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(indices, values, torch.Size(out.shape), device=device).coalesce()


def correlation_adjacency_from_returns(
    returns: np.ndarray,
    return_mask: np.ndarray,
    train_indices: np.ndarray,
    corr_threshold: float,
    corr_top_k: int,
    corr_min_overlap: int,
) -> np.ndarray:
    n_count = returns.shape[1]
    if train_indices.size == 0:
        return np.zeros((n_count, n_count), dtype=np.float32)

    train_ret = returns[train_indices].copy().astype(np.float32)
    train_ret[~return_mask[train_indices]] = np.nan
    corr = pd.DataFrame(train_ret).corr(min_periods=max(2, int(corr_min_overlap))).to_numpy(dtype=np.float32)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 0.0)
    abs_corr = np.abs(corr)

    if corr_top_k > 0 and corr_top_k < max(1, n_count - 1):
        sparse = np.zeros_like(corr)
        k = min(corr_top_k, n_count - 1)
        for i in range(n_count):
            idx = np.argpartition(abs_corr[i], -k)[-k:]
            sparse[i, idx] = corr[i, idx]
        corr = np.where(np.abs(sparse) >= np.abs(sparse.T), sparse, sparse.T)

    if corr_threshold > 0.0:
        corr[np.abs(corr) < corr_threshold] = 0.0

    np.fill_diagonal(corr, 0.0)
    return corr.astype(np.float32)


@dataclass
class MarketData:
    market: str
    dates: list[pd.Timestamp]
    symbols: list[str]
    features: np.ndarray  # [T,N,M]
    returns: np.ndarray  # [T,N]
    return_mask: np.ndarray  # [T,N]
    split_by_date: np.ndarray  # [T]
    train_indices: np.ndarray
    valid_indices: np.ndarray
    test_indices: np.ndarray
    static_adj_raw: np.ndarray  # [N,N]
    static_prop: np.ndarray  # [N,N]
    relation_prop_names: tuple[str, ...] = ()
    relation_props: np.ndarray | None = None  # [R,N,N]


@dataclass
class MarketTensorCache:
    features: torch.Tensor  # [T,N,M]
    returns: torch.Tensor  # [T,N]
    return_mask: torch.Tensor  # [T,N]
    static_prop: torch.Tensor  # [N,N] dense or sparse


def graph_density(prop: torch.Tensor) -> float:
    n = prop.shape[0]
    if n <= 1:
        return 0.0
    if prop.is_sparse:
        idx = prop.indices()
        nnz = int(prop._nnz())
        diag = int((idx[0] == idx[1]).sum().item())
    else:
        nnz = int((prop.abs() > 0).sum().item())
        diag = n
    return float(max(0, nnz - diag) / max(1, n * (n - 1)))


def graph_matmul(prop: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
    if prop.is_sparse:
        return torch.sparse.mm(prop, h)
    return torch.matmul(prop, h)


def graph_matmul_time_major(prop: torch.Tensor, h_time_major: torch.Tensor) -> torch.Tensor:
    if prop.is_sparse:
        return torch.stack([torch.sparse.mm(prop, h_t) for h_t in h_time_major], dim=0)
    return torch.matmul(prop.unsqueeze(0), h_time_major)


def cosine_relation_prop(node_repr: torch.Tensor, top_k: int) -> torch.Tensor:
    n = node_repr.shape[0]
    if n <= 1:
        return torch.zeros((n, n), dtype=node_repr.dtype, device=node_repr.device)
    node_repr = F.normalize(node_repr, dim=-1, eps=1e-8)
    sim = torch.matmul(node_repr, node_repr.transpose(0, 1))
    sim = sim - torch.eye(n, dtype=sim.dtype, device=sim.device)
    k = min(max(1, top_k), n - 1)
    top_vals, top_idx = torch.topk(sim, k=k, dim=1)
    sparse = torch.zeros_like(sim)
    sparse.scatter_(1, top_idx, torch.clamp(top_vals, min=0.0))
    sparse = torch.maximum(sparse, sparse.transpose(0, 1))
    deg = sparse.sum(dim=1)
    deg = torch.where(deg > 1e-8, deg, torch.ones_like(deg))
    inv_sqrt = deg.pow(-0.5)
    return (inv_sqrt[:, None] * sparse) * inv_sqrt[None, :]


def distance_relation_prop(node_scalar: torch.Tensor, top_k: int) -> torch.Tensor:
    n = node_scalar.shape[0]
    if n <= 1:
        return torch.zeros((n, n), dtype=node_scalar.dtype, device=node_scalar.device)
    dist = torch.abs(node_scalar[:, None] - node_scalar[None, :])
    sim = torch.exp(-dist)
    sim = sim - torch.eye(n, dtype=sim.dtype, device=sim.device)
    k = min(max(1, top_k), n - 1)
    top_vals, top_idx = torch.topk(sim, k=k, dim=1)
    sparse = torch.zeros_like(sim)
    sparse.scatter_(1, top_idx, top_vals)
    sparse = torch.maximum(sparse, sparse.transpose(0, 1))
    deg = sparse.sum(dim=1)
    deg = torch.where(deg > 1e-8, deg, torch.ones_like(deg))
    inv_sqrt = deg.pow(-0.5)
    return (inv_sqrt[:, None] * sparse) * inv_sqrt[None, :]


def build_dynamic_relation_props(x_seq: torch.Tensor, static_prop: torch.Tensor, dynamic_top_k: int) -> torch.Tensor:
    latest = x_seq[:, -1, :]
    trend = x_seq[:, -1, :] - x_seq[:, 0, :]
    vol = x_seq.std(dim=1, unbiased=False).mean(dim=1)
    rel_latest = cosine_relation_prop(latest, top_k=dynamic_top_k)
    rel_trend = cosine_relation_prop(trend, top_k=dynamic_top_k)
    rel_vol = distance_relation_prop(vol, top_k=dynamic_top_k)
    return torch.stack([static_prop, rel_latest, rel_trend, rel_vol], dim=0)


def dense_adjacency_from_edge_frame(gdf: pd.DataFrame, s2i: dict[str, int], n_count: int) -> np.ndarray:
    adj = np.zeros((n_count, n_count), dtype=np.float32)
    if gdf.empty:
        return adj
    src = gdf["src_symbol"].map(s2i).to_numpy()
    dst = gdf["dst_symbol"].map(s2i).to_numpy()
    w = pd.to_numeric(gdf["edge_weight"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float32)
    ok = (~pd.isna(src)) & (~pd.isna(dst))
    src = src[ok].astype(np.int64)
    dst = dst[ok].astype(np.int64)
    w = w[ok]
    np.add.at(adj, (src, dst), w)
    np.add.at(adj, (dst, src), w)
    return adj


def infer_feature_columns(features_path: Path) -> list[str]:
    sample = pd.read_csv(features_path, nrows=1)
    id_cols = {"market", "date", "symbol", "split"}
    feat_cols = [c for c in sample.columns if c not in id_cols]
    if not feat_cols:
        raise RuntimeError(f"No feature columns found in {features_path}")
    return feat_cols


def build_market_data(
    market: str,
    data_dir: Path,
    lookback: int,
    static_graph_source: str,
    graph_variant: str,
    max_symbols: int | None,
    corr_threshold: float,
    corr_top_k: int,
    corr_min_overlap: int,
    relation_base_variants: list[str] | None = None,
) -> MarketData:
    feat_cols = infer_feature_columns(data_dir / "node_features_daily.csv")
    features_df = pd.read_csv(
        data_dir / "node_features_daily.csv",
        usecols=["market", "date", "symbol", *feat_cols],
        parse_dates=["date"],
    )
    labels_df = pd.read_csv(
        data_dir / "labels_daily.csv",
        usecols=["market", "date", "symbol", "ret_1d_fwd"],
        parse_dates=["date"],
    )
    split_df = pd.read_csv(
        data_dir / "split_dates.csv",
        usecols=["market", "date", "split"],
        parse_dates=["date"],
    )

    fdf = features_df[features_df["market"] == market].copy()
    ldf = labels_df[labels_df["market"] == market].copy()
    sdf = split_df[split_df["market"] == market].copy()
    if fdf.empty or ldf.empty or sdf.empty:
        raise RuntimeError(f"Missing rows for market={market}")

    dates = sorted(pd.to_datetime(sdf["date"].unique()))
    symbols = sorted(set(fdf["symbol"].astype(str)) | set(ldf["symbol"].astype(str)))
    if max_symbols is not None:
        symbols = symbols[:max_symbols]

    d2i = {d: i for i, d in enumerate(dates)}
    s2i = {s: i for i, s in enumerate(symbols)}
    t_count = len(dates)
    n_count = len(symbols)
    m_count = len(feat_cols)

    features = np.zeros((t_count, n_count, m_count), dtype=np.float32)
    returns = np.zeros((t_count, n_count), dtype=np.float32)
    return_mask = np.zeros((t_count, n_count), dtype=bool)

    fdf = fdf[fdf["symbol"].isin(symbols)]
    ldf = ldf[ldf["symbol"].isin(symbols)]

    fi = fdf["date"].map(d2i).to_numpy()
    fj = fdf["symbol"].map(s2i).to_numpy()
    fv = fdf[feat_cols].to_numpy(dtype=np.float32)
    good = (~pd.isna(fi)) & (~pd.isna(fj))
    features[fi[good].astype(np.int64), fj[good].astype(np.int64), :] = fv[good]

    li = ldf["date"].map(d2i).to_numpy()
    lj = ldf["symbol"].map(s2i).to_numpy()
    lv = ldf["ret_1d_fwd"].to_numpy(dtype=np.float32)
    good_l = (~pd.isna(li)) & (~pd.isna(lj)) & (~np.isnan(lv))
    ii = li[good_l].astype(np.int64)
    jj = lj[good_l].astype(np.int64)
    vv = lv[good_l]
    returns[ii, jj] = vv
    return_mask[ii, jj] = True

    split_by_date = np.array(["outside"] * t_count, dtype=object)
    sd_i = sdf["date"].map(d2i).to_numpy()
    sd_s = sdf["split"].astype(str).to_numpy()
    for i, s in zip(sd_i, sd_s):
        if pd.isna(i):
            continue
        split_by_date[int(i)] = s

    usable = np.arange(lookback - 1, t_count, dtype=np.int64)
    usable = usable[return_mask[usable].any(axis=1)]
    train_indices = usable[split_by_date[usable] == "train"]
    valid_indices = usable[split_by_date[usable] == "valid"]
    test_indices = usable[split_by_date[usable] == "test"]

    if static_graph_source == "none":
        static_adj_raw = np.zeros((n_count, n_count), dtype=np.float32)
    elif static_graph_source == "correlation":
        static_adj_raw = correlation_adjacency_from_returns(
            returns=returns,
            return_mask=return_mask,
            train_indices=train_indices,
            corr_threshold=corr_threshold,
            corr_top_k=corr_top_k,
            corr_min_overlap=corr_min_overlap,
        )
    elif static_graph_source == "relation":
        graph_df = pd.read_csv(
            data_dir / "graph_edges_static.csv",
            usecols=["market", "graph_variant", "src_symbol", "dst_symbol", "edge_weight"],
        )
        gdf = graph_df[
            (graph_df["market"] == market)
            & (graph_df["graph_variant"] == graph_variant)
            & (graph_df["src_symbol"].isin(symbols))
            & (graph_df["dst_symbol"].isin(symbols))
        ].copy()
        static_adj_raw = dense_adjacency_from_edge_frame(gdf=gdf, s2i=s2i, n_count=n_count)
    else:
        raise ValueError(f"Unsupported static_graph_source={static_graph_source}")

    features = sanitize_feature_array(features)
    static_prop = normalize_adjacency_dense_np(static_adj_raw)
    relation_props: np.ndarray | None = None
    relation_prop_names: tuple[str, ...] = ()
    if relation_base_variants:
        graph_path = data_dir / "graph_edges_static.csv"
        if not graph_path.exists():
            raise RuntimeError(f"Missing graph_edges_static.csv for relation-aware variants in {data_dir}")
        graph_df = pd.read_csv(
            graph_path,
            usecols=["market", "graph_variant", "src_symbol", "dst_symbol", "edge_weight"],
        )
        relation_df = graph_df[
            (graph_df["market"] == market)
            & (graph_df["graph_variant"].isin(relation_base_variants))
            & (graph_df["src_symbol"].isin(symbols))
            & (graph_df["dst_symbol"].isin(symbols))
        ].copy()
        relation_prop_list: list[np.ndarray] = []
        for variant in relation_base_variants:
            gdf = relation_df[relation_df["graph_variant"] == variant]
            relation_adj_raw = dense_adjacency_from_edge_frame(gdf=gdf, s2i=s2i, n_count=n_count)
            relation_prop_list.append(normalize_adjacency_dense_np(relation_adj_raw))
        relation_props = np.stack(relation_prop_list, axis=0).astype(np.float32)
        relation_prop_names = tuple(relation_base_variants)
    return MarketData(
        market=market,
        dates=dates,
        symbols=symbols,
        features=features,
        returns=returns,
        return_mask=return_mask,
        split_by_date=split_by_date,
        train_indices=train_indices,
        valid_indices=valid_indices,
        test_indices=test_indices,
        static_adj_raw=static_adj_raw,
        static_prop=static_prop,
        relation_prop_names=relation_prop_names,
        relation_props=relation_props,
    )


def build_sequence(features: np.ndarray, t_idx: int, lookback: int) -> np.ndarray:
    return features[t_idx - lookback + 1 : t_idx + 1, :, :].transpose(1, 0, 2)


def build_sequence_tensor(features: torch.Tensor, t_idx: int, lookback: int) -> torch.Tensor:
    return features[t_idx - lookback + 1 : t_idx + 1].permute(1, 0, 2).contiguous()


def sanitize_feature_array(features: np.ndarray) -> np.ndarray:
    if np.isfinite(features).all():
        return features.astype(np.float32, copy=False)
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)


def apply_train_standardization(md: MarketData) -> None:
    train_feat = md.features[md.train_indices]  # [T_train, N, M]
    if train_feat.size == 0:
        md.features = sanitize_feature_array(md.features)
        return
    mu = np.nanmean(train_feat, axis=0, keepdims=True)
    sigma = np.nanstd(train_feat, axis=0, keepdims=True)
    mu = np.nan_to_num(mu, nan=0.0, posinf=0.0, neginf=0.0)
    sigma = np.nan_to_num(sigma, nan=1.0, posinf=1.0, neginf=1.0)
    sigma = np.where(sigma > 1e-8, sigma, 1.0)
    md.features = sanitize_feature_array((md.features - mu) / sigma)


def build_market_tensor_cache(
    md: MarketData,
    device: torch.device,
    static_sparse_top_k: int = 0,
    use_sparse_static_prop: bool = False,
) -> MarketTensorCache:
    if static_sparse_top_k > 0:
        static_adj_copy = topk_sparsify_adjacency_np(md.static_adj_raw, top_k=static_sparse_top_k)
        static_prop = normalize_adjacency_sparse_torch(static_adj_copy, device=device)
    elif use_sparse_static_prop:
        static_prop = normalize_adjacency_sparse_torch(md.static_adj_raw, device=device)
    else:
        static_prop = torch.tensor(md.static_prop, dtype=torch.float32, device=device)
    return MarketTensorCache(
        features=torch.tensor(md.features, dtype=torch.float32, device=device),
        returns=torch.tensor(md.returns, dtype=torch.float32, device=device),
        return_mask=torch.tensor(md.return_mask, dtype=torch.bool, device=device),
        static_prop=static_prop,
    )


def pairwise_hinge(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, num_pairs: int) -> torch.Tensor:
    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
    if idx.numel() < 2:
        return pred.new_zeros(())
    n = idx.numel()
    a = idx[torch.randint(0, n, (num_pairs,), device=pred.device)]
    b = idx[torch.randint(0, n, (num_pairs,), device=pred.device)]
    keep = a != b
    if keep.sum() == 0:
        return pred.new_zeros(())
    a = a[keep]
    b = b[keep]
    return torch.relu(-((pred[a] - pred[b]) * (target[a] - target[b]))).mean()


class TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation, padding=pad)
        self.norm = nn.LayerNorm(channels)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv1(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        y = F.gelu(self.conv2(y))
        y = F.dropout(y, p=self.dropout, training=self.training)
        y = y.transpose(1, 2)
        y = self.norm(y)
        y = y.transpose(1, 2)
        return F.gelu(x + y)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        encoder_type: str,
        feature_dim: int,
        hidden_dim: int,
        lookback: int,
        dropout: float,
        tcn_levels: int,
        tcn_kernel_size: int,
        transformer_heads: int,
        transformer_layers: int,
        transformer_ff_dim: int,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type
        self.lookback = lookback
        self.hidden_dim = hidden_dim
        if encoder_type == "gru":
            self.gru = nn.GRU(input_size=feature_dim, hidden_size=hidden_dim, batch_first=True)
        elif encoder_type == "tcn":
            self.in_conv = nn.Conv1d(feature_dim, hidden_dim, kernel_size=1)
            self.tcn_blocks = nn.ModuleList(
                [TCNBlock(hidden_dim, tcn_kernel_size, 2**i, dropout=dropout) for i in range(tcn_levels)]
            )
        elif encoder_type == "transformer":
            self.in_proj = nn.Linear(feature_dim, hidden_dim)
            self.pos = nn.Parameter(torch.zeros(1, lookback, hidden_dim))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=transformer_heads,
                dim_feedforward=transformer_ff_dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=transformer_layers)
        else:
            raise ValueError(f"Unsupported encoder_type={encoder_type}")

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        # x_seq: [N,L,M]
        if self.encoder_type == "gru":
            h, _ = self.gru(x_seq)
            return h[:, -1, :]
        if self.encoder_type == "tcn":
            x = x_seq.transpose(1, 2)  # [N,M,L]
            z = self.in_conv(x)
            for block in self.tcn_blocks:
                z = block(z)
            return z[:, :, -1]
        z = self.in_proj(x_seq)
        z = z + self.pos[:, : z.shape[1], :]
        z = self.encoder(z)
        return z[:, -1, :]


class GraphSAGELayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.nei_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        agg = graph_matmul(prop, h)
        z = self.self_lin(h) + self.nei_lin(agg)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.norm(h + z)


class TemporalGraphSAGELayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.nei_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        # h_seq: [N,L,D], prop: [N,N]
        h_time_major = h_seq.permute(1, 0, 2)  # [L,N,D]
        agg = graph_matmul_time_major(prop, h_time_major)
        z = self.self_lin(h_time_major) + self.nei_lin(agg)
        z = F.gelu(z)
        z = F.dropout(z, p=self.dropout, training=self.training)
        out = self.norm(h_time_major + z)
        return out.permute(1, 0, 2)


def build_prediction_head(hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, 1),
    )


def bounded_sigma_from_raw(
    raw_sigma: torch.Tensor,
    sigma_min: float,
    sigma_max: float,
) -> torch.Tensor:
    if sigma_max <= sigma_min:
        raise ValueError(f"sigma_max ({sigma_max}) must be greater than sigma_min ({sigma_min})")
    span = sigma_max - sigma_min
    return sigma_min + span * torch.sigmoid(raw_sigma)


class NoGraphTemporalModel(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder,
        hidden_dim: int,
        dropout: float,
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
        h = self.encoder(x_seq)
        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        return mu, sigma, None, 0.0, None

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        mu, _, _, density, _ = self.predict_distribution(x_seq, static_prop)
        return mu, None, density


class StaticGraphSAGEModel(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder,
        hidden_dim: int,
        dropout: float,
        layers: int,
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.layers = nn.ModuleList([GraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(layers)])
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
        h = self.encoder(x_seq)
        for layer in self.layers:
            h = layer(h, static_prop)
        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        density = graph_density(static_prop)
        return mu, sigma, None, density, None

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        mu, _, _, density, _ = self.predict_distribution(x_seq, static_prop)
        return mu, None, density


class RTGCNStaticModel(nn.Module):
    """Static-graph RT-GCN approximation: graph propagation per day, then temporal encoding."""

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
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalGraphSAGELayer(hidden_dim, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = TemporalEncoder(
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
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
        h_seq = self.in_proj(x_seq)
        for layer in self.graph_layers:
            h_seq = layer(h_seq, static_prop)
        h = self.temporal(h_seq)
        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        density = graph_density(static_prop)
        return mu, sigma, None, density, None

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        mu, _, _, density, _ = self.predict_distribution(x_seq, static_prop)
        return mu, None, density


class TemporalDynamicRelGraphLayer(nn.Module):
    def __init__(self, dim: int, num_relations: int, dropout: float) -> None:
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_relations)])
        self.gate = nn.Linear(dim, num_relations + 1)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, relation_props: torch.Tensor) -> torch.Tensor:
        h_time_major = h_seq.permute(1, 0, 2)  # [L,N,D]
        msgs = [self.self_lin(h_time_major)]
        for idx, rel_lin in enumerate(self.rel_lins):
            agg = graph_matmul_time_major(relation_props[idx], h_time_major)
            msgs.append(rel_lin(agg))
        msg_stack = torch.stack(msgs, dim=2)  # [L,N,R+1,D]
        gates = torch.softmax(self.gate(h_time_major), dim=-1).unsqueeze(-1)
        fused = (msg_stack * gates).sum(dim=2)
        fused = F.gelu(fused)
        fused = F.dropout(fused, p=self.dropout, training=self.training)
        out = self.norm(h_time_major + fused)
        return out.permute(1, 0, 2)


class RTGCNDynamicRelationalModel(nn.Module):
    """Graph-first temporal model with static + dynamic relation channels."""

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
        dynamic_top_k: int = 20,
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.dynamic_top_k = dynamic_top_k
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalDynamicRelGraphLayer(hidden_dim, num_relations=4, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = TemporalEncoder(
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
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def build_relation_props(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> torch.Tensor:
        return build_dynamic_relation_props(x_seq, static_prop, dynamic_top_k=self.dynamic_top_k)

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
        relation_props = self.build_relation_props(x_seq, static_prop)
        h_seq = self.in_proj(x_seq)
        for layer in self.graph_layers:
            h_seq = layer(h_seq, relation_props)
        h = self.temporal(h_seq)
        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        density = float(
            ((relation_props.abs() > 0).any(dim=0).float().sum() - relation_props.shape[1])
            / max(1, relation_props.shape[1] * (relation_props.shape[1] - 1))
        )
        return mu, sigma, None, density, None

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        mu, _, _, density, _ = self.predict_distribution(x_seq, static_prop)
        return mu, None, density


def build_topk_attention(smoothed: torch.Tensor, top_k: int) -> tuple[torch.Tensor, float]:
    n = smoothed.shape[0]
    if n <= 1:
        return torch.zeros_like(smoothed), 0.0
    k_top = min(top_k, n - 1)
    if k_top <= 0:
        return torch.zeros_like(smoothed), 0.0
    logits_for_topk = smoothed.clone()
    logits_for_topk.fill_diagonal_(-1e9)
    top_vals, top_idx = torch.topk(logits_for_topk, k=k_top, dim=1)
    sparse_logits = torch.full_like(logits_for_topk, -1e9)
    sparse_logits.scatter_(1, top_idx, top_vals)
    attn = torch.softmax(sparse_logits, dim=1)
    attn = torch.nan_to_num(attn, nan=0.0, posinf=0.0, neginf=0.0)
    eye = torch.eye(n, dtype=attn.dtype, device=attn.device)
    attn = attn * (1.0 - eye)
    row_sum = attn.sum(dim=1, keepdim=True).clamp_min(1e-8)
    attn = attn / row_sum
    density = float(((attn > 0).float().sum() - n) / max(1, n * (n - 1)))
    return attn, density


class FactorNodeBlock(nn.Module):
    def __init__(self, hidden_dim: int, num_factor_nodes: int, dropout: float) -> None:
        super().__init__()
        self.num_factor_nodes = num_factor_nodes
        self.dropout = dropout
        self.factor_tokens = nn.Parameter(torch.randn(num_factor_nodes, hidden_dim, dtype=torch.float32) * 0.02)
        self.stock_proj = nn.Linear(hidden_dim, hidden_dim)
        self.factor_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.num_factor_nodes <= 0:
            return h
        d = h.shape[1]
        scale = 1.0 / math.sqrt(max(1, d))
        s = self.stock_proj(h)
        f = self.factor_proj(self.factor_tokens)

        stock_factor = torch.matmul(s, f.transpose(0, 1)) * scale  # [N,F]
        factor_over_stocks = torch.softmax(stock_factor.transpose(0, 1), dim=1)  # [F,N]
        factor_ctx = torch.matmul(factor_over_stocks, h)  # [F,D]
        factors = f + factor_ctx

        factor_to_stock = torch.softmax(torch.matmul(s, factors.transpose(0, 1)) * scale, dim=1)  # [N,F]
        msg = torch.matmul(factor_to_stock, factors)
        msg = self.out_proj(msg)
        msg = F.gelu(msg)
        msg = F.dropout(msg, p=self.dropout, training=self.training)
        return self.norm(h + msg)


class TemporalHierRelationAttentionLayer(nn.Module):
    def __init__(self, dim: int, num_relations: int, dropout: float) -> None:
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.rel_lins = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_relations)])
        self.rel_attn = nn.Linear(dim, num_relations)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h_seq: torch.Tensor, relation_props: torch.Tensor) -> torch.Tensor:
        h_time_major = h_seq.permute(1, 0, 2)  # [L,N,D]
        rel_msgs: list[torch.Tensor] = []
        for idx, rel_lin in enumerate(self.rel_lins):
            agg = graph_matmul_time_major(relation_props[idx], h_time_major)
            rel_msgs.append(rel_lin(agg))
        rel_stack = torch.stack(rel_msgs, dim=2)  # [L,N,R,D]
        rel_weights = torch.softmax(self.rel_attn(h_time_major), dim=-1).unsqueeze(-1)
        fused_rel = (rel_stack * rel_weights).sum(dim=2)
        out = self.self_lin(h_time_major) + fused_rel
        out = F.gelu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        out = self.norm(h_time_major + out)
        return out.permute(1, 0, 2)


class HierRelationalRankingModel(nn.Module):
    """Ranking-first hierarchical model inspired by relation-attention papers."""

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
        dynamic_top_k: int = 20,
    ) -> None:
        super().__init__()
        self.dynamic_top_k = dynamic_top_k
        self.in_proj = nn.Linear(feature_dim, hidden_dim)
        self.graph_layers = nn.ModuleList(
            [TemporalHierRelationAttentionLayer(hidden_dim, num_relations=4, dropout=dropout) for _ in range(graph_layers)]
        )
        self.temporal = TemporalEncoder(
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
        self.factor_block = FactorNodeBlock(hidden_dim, num_factor_nodes=4, dropout=dropout)
        self.score_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
        relation_props = build_dynamic_relation_props(x_seq, static_prop, dynamic_top_k=self.dynamic_top_k)
        h_seq = self.in_proj(x_seq)
        for layer in self.graph_layers:
            h_seq = layer(h_seq, relation_props)
        h = self.temporal(h_seq)
        h = self.factor_block(h)
        mu = self.score_head(h).squeeze(-1)
        sigma = torch.ones_like(mu)
        n = relation_props.shape[1]
        density = float(((relation_props.abs() > 0).any(dim=0).float().sum() - n) / max(1, n * (n - 1)))
        return mu, sigma, None, density, None

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        mu, _, _, density, _ = self.predict_distribution(x_seq, static_prop)
        return mu, None, density


class LearnedSparseTopKModel(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder,
        hidden_dim: int,
        dropout: float,
        top_k: int,
        use_memory: bool,
        memory_decay: float,
        static_prior_weight: float,
        num_factor_nodes: int,
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.top_k = top_k
        self.use_memory = use_memory
        self.memory_decay = memory_decay
        self.static_prior_weight = static_prior_weight
        self.q = nn.Linear(hidden_dim, hidden_dim)
        self.k = nn.Linear(hidden_dim, hidden_dim)
        self.v = nn.Linear(hidden_dim, hidden_dim)
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.factor_block = FactorNodeBlock(hidden_dim, num_factor_nodes=num_factor_nodes, dropout=dropout)
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
        memory_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor]:
        h = self.encoder(x_seq)  # [N,D]
        q = self.q(h)
        k = self.k(h)
        v = self.v(h)
        scale = 1.0 / math.sqrt(max(1, q.shape[1]))
        raw_logits = torch.matmul(q, k.transpose(0, 1)) * scale
        raw_logits = raw_logits + self.static_prior_weight * static_prop
        raw_logits = raw_logits - torch.diag(torch.diag(raw_logits))

        if self.use_memory and memory_logits is not None:
            smoothed = self.memory_decay * memory_logits + (1.0 - self.memory_decay) * raw_logits
        else:
            smoothed = raw_logits

        n = smoothed.shape[0]
        if n <= 1:
            mu = self.mu_head(h).squeeze(-1)
            sigma = bounded_sigma_from_raw(
                self.sigma_head(h).squeeze(-1),
                sigma_min=self.uncertainty_eps,
                sigma_max=self.sigma_max,
            )
            edge_prob = torch.zeros_like(smoothed)
            return mu, sigma, smoothed.detach(), 0.0, edge_prob

        attn, density = build_topk_attention(smoothed, self.top_k)

        msg = torch.matmul(attn, v)
        h2 = self.out_lin(msg)
        h2 = F.gelu(h2)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h = self.norm(h + h2)
        h = self.factor_block(h)

        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        next_memory = smoothed.detach() if self.use_memory else None
        edge_prob = torch.sigmoid(smoothed)
        edge_prob = edge_prob - torch.diag(torch.diag(edge_prob))
        return mu, sigma, next_memory, density, edge_prob

    def forward(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
        memory_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float, torch.Tensor]:
        mu, _, next_memory, density, edge_prob = self.predict_distribution(x_seq, static_prop, memory_logits)
        return mu, next_memory, density, edge_prob


class EdgePredictorTopKModel(nn.Module):
    def __init__(
        self,
        encoder: TemporalEncoder,
        hidden_dim: int,
        dropout: float,
        top_k: int,
        use_memory: bool,
        memory_decay: float,
        static_prior_weight: float,
        num_factor_nodes: int,
        uncertainty_eps: float = 1e-4,
        sigma_max: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.top_k = top_k
        self.use_memory = use_memory
        self.memory_decay = memory_decay
        self.static_prior_weight = static_prior_weight
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.out_lin = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = dropout
        self.factor_block = FactorNodeBlock(hidden_dim, num_factor_nodes=num_factor_nodes, dropout=dropout)
        self.mu_head = build_prediction_head(hidden_dim, dropout)
        self.head = self.mu_head
        self.sigma_head = build_prediction_head(hidden_dim, dropout)
        self.uncertainty_eps = uncertainty_eps
        self.sigma_max = sigma_max

    def predict_distribution(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
        memory_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor]:
        h = self.encoder(x_seq)  # [N,D]
        n, d = h.shape
        h_i = h.unsqueeze(1).expand(n, n, d)
        h_j = h.unsqueeze(0).expand(n, n, d)
        pair = torch.cat([h_i, h_j, h_i * h_j], dim=-1)
        raw_logits = self.edge_mlp(pair).squeeze(-1)
        raw_logits = raw_logits + self.static_prior_weight * static_prop
        raw_logits = raw_logits - torch.diag(torch.diag(raw_logits))

        if self.use_memory and memory_logits is not None:
            smoothed = self.memory_decay * memory_logits + (1.0 - self.memory_decay) * raw_logits
        else:
            smoothed = raw_logits

        if n <= 1:
            mu = self.mu_head(h).squeeze(-1)
            sigma = bounded_sigma_from_raw(
                self.sigma_head(h).squeeze(-1),
                sigma_min=self.uncertainty_eps,
                sigma_max=self.sigma_max,
            )
            edge_prob = torch.zeros_like(smoothed)
            return mu, sigma, smoothed.detach(), 0.0, edge_prob

        attn, density = build_topk_attention(smoothed, self.top_k)
        msg = torch.matmul(attn, h)
        h2 = self.out_lin(msg)
        h2 = F.gelu(h2)
        h2 = F.dropout(h2, p=self.dropout, training=self.training)
        h = self.norm(h + h2)
        h = self.factor_block(h)

        mu = self.mu_head(h).squeeze(-1)
        sigma = bounded_sigma_from_raw(
            self.sigma_head(h).squeeze(-1),
            sigma_min=self.uncertainty_eps,
            sigma_max=self.sigma_max,
        )
        next_memory = smoothed.detach() if self.use_memory else None
        edge_prob = torch.sigmoid(smoothed)
        edge_prob = edge_prob - torch.diag(torch.diag(edge_prob))
        return mu, sigma, next_memory, density, edge_prob

    def forward(
        self,
        x_seq: torch.Tensor,
        static_prop: torch.Tensor,
        memory_logits: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, float, torch.Tensor]:
        mu, _, next_memory, density, edge_prob = self.predict_distribution(x_seq, static_prop, memory_logits)
        return mu, next_memory, density, edge_prob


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
    learned_top_k: int,
    memory_decay: float,
    static_prior_weight: float,
    num_factor_nodes: int,
    uncertainty_eps: float,
    sigma_max: float,
) -> nn.Module:
    encoder = TemporalEncoder(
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
    spec = PARADIGM_SPECS[paradigm]
    if spec["kind"] == "no_graph":
        return NoGraphTemporalModel(
            encoder=encoder,
            hidden_dim=hidden_dim,
            dropout=dropout,
            uncertainty_eps=uncertainty_eps,
            sigma_max=sigma_max,
        )
    if spec["kind"] == "static_graph":
        return StaticGraphSAGEModel(
            encoder=encoder,
            hidden_dim=hidden_dim,
            dropout=dropout,
            layers=gnn_layers,
            uncertainty_eps=uncertainty_eps,
            sigma_max=sigma_max,
        )
    if spec["kind"] == "graph_then_temporal":
        if paradigm == "hier_relational_rank":
            return HierRelationalRankingModel(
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
                dynamic_top_k=max(4, learned_top_k),
            )
        if paradigm == "rtgcn_dynamic_relational":
            return RTGCNDynamicRelationalModel(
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
                dynamic_top_k=max(4, learned_top_k),
                uncertainty_eps=uncertainty_eps,
                sigma_max=sigma_max,
            )
        return RTGCNStaticModel(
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
            uncertainty_eps=uncertainty_eps,
            sigma_max=sigma_max,
        )
    if spec["kind"] == "learned_sparse":
        return LearnedSparseTopKModel(
            encoder=encoder,
            hidden_dim=hidden_dim,
            dropout=dropout,
            top_k=learned_top_k,
            use_memory=bool(spec["use_memory"]),
            memory_decay=memory_decay,
            static_prior_weight=static_prior_weight,
            num_factor_nodes=num_factor_nodes if bool(spec.get("use_factors", False)) else 0,
            uncertainty_eps=uncertainty_eps,
            sigma_max=sigma_max,
        )
    return EdgePredictorTopKModel(
        encoder=encoder,
        hidden_dim=hidden_dim,
        dropout=dropout,
        top_k=learned_top_k,
        use_memory=bool(spec["use_memory"]),
        memory_decay=memory_decay,
        static_prior_weight=static_prior_weight,
        num_factor_nodes=num_factor_nodes if bool(spec.get("use_factors", False)) else 0,
        uncertainty_eps=uncertainty_eps,
        sigma_max=sigma_max,
    )


def better_by_val(curr: dict[str, float], best: dict[str, float] | None) -> bool:
    if best is None:
        return True
    eps = 1e-12
    if curr["val_sr"] > best["val_sr"] + eps:
        return True
    if abs(curr["val_sr"] - best["val_sr"]) <= eps and curr["val_irr"] > best["val_irr"] + eps:
        return True
    if abs(curr["val_sr"] - best["val_sr"]) <= eps and abs(curr["val_irr"] - best["val_irr"]) <= eps:
        return curr["val_loss"] < best["val_loss"] - eps
    return False


def run_model_day(
    model: nn.Module,
    paradigm: str,
    x: torch.Tensor,
    static_prop: torch.Tensor,
    memory_logits: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, float, torch.Tensor | None]:
    kind = PARADIGM_SPECS[paradigm]["kind"]
    if kind in {"no_graph", "static_graph", "graph_then_temporal"}:
        mu, sigma, mem, density, edge_prob = model.predict_distribution(x, static_prop)  # type: ignore[attr-defined]
        return mu, sigma, mem, density, edge_prob
    mu, sigma, mem, density, edge_prob = model.predict_distribution(x, static_prop, memory_logits)  # type: ignore[attr-defined]
    return mu, sigma, mem, density, edge_prob


def evaluate(
    model: nn.Module,
    paradigm: str,
    md: MarketData,
    tensor_cache: MarketTensorCache,
    indices: np.ndarray,
    lookback: int,
    top_k: int,
    positive_only: bool,
    signal_threshold: float,
    alpha: float,
    num_pairs: int,
    device: torch.device,
    static_prop: torch.Tensor,
    collect_artifacts: bool = True,
) -> dict[str, Any]:
    model.eval()
    spec = PARADIGM_SPECS[paradigm]
    loss_sum = 0.0
    mse_sum = 0.0
    loss_count = 0
    day_returns: list[float] = []
    ic_values: list[float] = []
    signal_ic_values: list[float] = []
    turnover_sum = 0.0
    density_sum = 0.0
    diracc_sum = 0.0
    avg_sigma_sum = 0.0
    avg_signal_sum = 0.0
    selected_count_sum = 0.0
    selected_return_sum = 0.0
    universe_return_sum = 0.0
    selected_spread_sum = 0.0
    invested_days = 0
    day_count = 0
    day_turnover: list[float] = [] if collect_artifacts else []
    day_density: list[float] = [] if collect_artifacts else []
    day_dates: list[str] = [] if collect_artifacts else []
    day_avg_sigma: list[float] = [] if collect_artifacts else []
    day_avg_signal: list[float] = [] if collect_artifacts else []
    day_selected_count: list[int] = [] if collect_artifacts else []
    day_signal_ic: list[float] = [] if collect_artifacts else []
    day_selected_return: list[float] = [] if collect_artifacts else []
    day_universe_return: list[float] = [] if collect_artifacts else []
    day_selected_spread: list[float] = [] if collect_artifacts else []
    selection_rows: list[dict[str, Any]] = [] if collect_artifacts else []
    prev_selected: set[int] | None = None
    memory_logits = torch.zeros_like(static_prop)
    with torch.inference_mode():
        for t_idx in indices:
            x = build_sequence_tensor(tensor_cache.features, int(t_idx), lookback)
            y = tensor_cache.returns[int(t_idx)]
            m = tensor_cache.return_mask[int(t_idx)]
            y_np = md.returns[int(t_idx)]
            m_np = md.return_mask[int(t_idx)]
            if m_np.sum() < 2:
                continue

            mu, sigma, mem_new, density, _ = run_model_day(
                model=model,
                paradigm=paradigm,
                x=x,
                static_prop=static_prop,
                memory_logits=memory_logits,
            )
            if PARADIGM_SPECS[paradigm]["use_memory"] and mem_new is not None:
                memory_logits = mem_new

            mse = ((mu[m] - y[m]) ** 2).mean()
            loss = compute_prediction_loss(
                pred=mu,
                target=y,
                sigma=sigma,
                mask=m,
                loss_mode=str(spec["loss_mode"]),
                alpha=alpha,
                num_pairs=num_pairs,
            )
            loss_sum += float(loss.item())
            mse_sum += float(mse.item())
            loss_count += 1

            p = mu[m].detach().cpu().numpy()
            s = sigma[m].detach().cpu().numpy()
            yy = y[m].detach().cpu().numpy()
            diracc = float((np.sign(p) == np.sign(yy)).mean())
            local_idx, signal = select_portfolio_by_mode(
                p,
                s,
                top_k=top_k,
                positive_only=positive_only,
                signal_threshold=signal_threshold,
                selection_score=str(spec["selection_score"]),
            )
            valid_global = np.flatnonzero(m_np)
            selected = {int(valid_global[i]) for i in local_idx}
            if local_idx.size > 0:
                selected_ret = float(np.mean(yy[local_idx]))
                day_returns.append(selected_ret)
            else:
                selected_ret = 0.0
                day_returns.append(0.0)
            universe_ret = float(np.mean(yy)) if yy.size > 0 else 0.0
            selected_spread = selected_ret - universe_ret
            day_date = str(md.dates[int(t_idx)].date()) if collect_artifacts else ""
            if collect_artifacts:
                for rank, local_pos in enumerate(local_idx, start=1):
                    global_idx = int(valid_global[int(local_pos)])
                    selection_rows.append(
                        {
                            "date": day_date,
                            "symbol": md.symbols[global_idx],
                            "selected_rank": rank,
                            "global_symbol_index": global_idx,
                            "pred_mu": float(p[int(local_pos)]),
                            "pred_sigma": float(s[int(local_pos)]),
                            "pred_signal": float(signal[int(local_pos)]),
                            "realized_return_1d": float(yy[int(local_pos)]),
                        }
                    )
            ic = spearman_ic(p, yy)
            if not np.isnan(ic):
                ic_values.append(float(ic))
            signal_ic = spearman_ic(signal, yy)
            if not np.isnan(signal_ic):
                signal_ic_values.append(float(signal_ic))
            turnover = compute_turnover(prev_selected, selected)
            prev_selected = selected
            density_val = float(density)
            avg_sigma = float(np.mean(s)) if s.size > 0 else 0.0
            avg_signal = float(np.mean(signal)) if signal.size > 0 else 0.0
            selected_count = int(local_idx.size)
            turnover_sum += turnover
            density_sum += density_val
            diracc_sum += diracc
            avg_sigma_sum += avg_sigma
            avg_signal_sum += avg_signal
            selected_count_sum += selected_count
            selected_return_sum += selected_ret
            universe_return_sum += universe_ret
            selected_spread_sum += selected_spread
            invested_days += int(selected_count > 0)
            day_count += 1
            if collect_artifacts:
                day_turnover.append(turnover)
                day_density.append(density_val)
                day_dates.append(day_date)
                day_avg_sigma.append(avg_sigma)
                day_avg_signal.append(avg_signal)
                day_selected_count.append(selected_count)
                day_signal_ic.append(float(signal_ic) if not np.isnan(signal_ic) else float("nan"))
                day_selected_return.append(selected_ret)
                day_universe_return.append(universe_ret)
                day_selected_spread.append(selected_spread)

    dr = np.array(day_returns, dtype=np.float64)
    ic_arr = np.array(ic_values, dtype=np.float64)
    ic_mean = float(np.mean(ic_arr)) if ic_arr.size > 0 else 0.0
    ic_std = float(np.std(ic_arr, ddof=1)) if ic_arr.size > 1 else 0.0
    icir = float(ic_mean / ic_std) if ic_std > 1e-12 else 0.0
    signal_ic_arr = np.array(signal_ic_values, dtype=np.float64)
    signal_ic_mean = float(np.mean(signal_ic_arr)) if signal_ic_arr.size > 0 else 0.0
    signal_ic_std = float(np.std(signal_ic_arr, ddof=1)) if signal_ic_arr.size > 1 else 0.0
    signal_icir = float(signal_ic_mean / signal_ic_std) if signal_ic_std > 1e-12 else 0.0
    return {
        "loss": (loss_sum / loss_count) if loss_count > 0 else 0.0,
        "mse": (mse_sum / loss_count) if loss_count > 0 else 0.0,
        "annualized_irr": annualized_irr(dr),
        "sharpe_ratio": sharpe_ratio(dr),
        "ic": ic_mean,
        "icir": icir,
        "signal_ic": signal_ic_mean,
        "signal_icir": signal_icir,
        "directional_accuracy": (diracc_sum / day_count) if day_count > 0 else 0.0,
        "turnover": (turnover_sum / day_count) if day_count > 0 else 0.0,
        "edge_density": (density_sum / day_count) if day_count > 0 else 0.0,
        "avg_sigma": (avg_sigma_sum / day_count) if day_count > 0 else 0.0,
        "avg_signal": (avg_signal_sum / day_count) if day_count > 0 else 0.0,
        "avg_selected_count": (selected_count_sum / day_count) if day_count > 0 else 0.0,
        "avg_selected_return": (selected_return_sum / day_count) if day_count > 0 else 0.0,
        "avg_universe_return": (universe_return_sum / day_count) if day_count > 0 else 0.0,
        "avg_selected_return_spread": (selected_spread_sum / day_count) if day_count > 0 else 0.0,
        "invested_fraction": (invested_days / day_count) if day_count > 0 else 0.0,
        "num_days": int(len(day_returns)),
        "dates": day_dates,
        "daily_returns": day_returns,
        "daily_ic": ic_values if collect_artifacts else [],
        "daily_signal_ic": day_signal_ic,
        "daily_turnover": day_turnover,
        "daily_density": day_density,
        "daily_avg_sigma": day_avg_sigma,
        "daily_avg_signal": day_avg_signal,
        "daily_selected_count": day_selected_count,
        "daily_selected_return": day_selected_return,
        "daily_universe_return": day_universe_return,
        "daily_selected_return_spread": day_selected_spread,
        "selection_rows": selection_rows,
    }


def train_one(
    md: MarketData,
    tensor_cache: MarketTensorCache,
    paradigm: str,
    temporal_encoder: str,
    lookback: int,
    hidden_dim: int,
    gnn_layers: int,
    dropout: float,
    alpha: float,
    num_pairs: int,
    max_lr: float,
    scheduler_name: str,
    epochs: int,
    patience: int,
    top_k: int,
    positive_only: bool,
    tcn_levels: int,
    tcn_kernel_size: int,
    transformer_heads: int,
    transformer_layers: int,
    transformer_ff_dim: int,
    signal_threshold: float,
    learned_top_k: int,
    memory_decay: float,
    static_prior_weight: float,
    num_factor_nodes: int,
    uncertainty_eps: float,
    sigma_max: float,
    edge_reg_sparsity: float,
    edge_reg_smoothness: float,
    edge_reg_diversity: float,
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    model = build_model(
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
        learned_top_k=learned_top_k,
        memory_decay=memory_decay,
        static_prior_weight=static_prior_weight,
        num_factor_nodes=num_factor_nodes,
        uncertainty_eps=uncertainty_eps,
        sigma_max=sigma_max,
    ).to(device)

    static_prop = tensor_cache.static_prop
    optimizer = torch.optim.Adam(model.parameters(), lr=max_lr)
    scheduler = build_scheduler(
        optimizer=optimizer,
        scheduler_name=scheduler_name,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=len(md.train_indices),
    )

    best_state = None
    best_snapshot: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    no_improve = 0

    spec = PARADIGM_SPECS[paradigm]
    kind = str(spec["kind"])
    use_memory = bool(spec["use_memory"])
    use_learned_graph = is_learned_kind(kind)
    use_temporal_smooth = use_learned_graph and edge_reg_smoothness > 0.0
    loss_mode = str(spec["loss_mode"])
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        require_order = use_memory or use_temporal_smooth
        train_days = np.sort(md.train_indices.copy()) if require_order else md.train_indices.copy()
        if not require_order:
            np.random.shuffle(train_days)

        losses: list[float] = []
        base_losses: list[float] = []
        reg_sparse_vals: list[float] = []
        reg_smooth_vals: list[float] = []
        reg_div_vals: list[float] = []
        memory_logits = torch.zeros_like(static_prop)
        prev_edge_prob: torch.Tensor | None = None
        for t_idx in train_days:
            x = build_sequence_tensor(tensor_cache.features, int(t_idx), lookback)
            y = tensor_cache.returns[int(t_idx)]
            m = tensor_cache.return_mask[int(t_idx)]
            m_np = md.return_mask[int(t_idx)]
            if m_np.sum() < 2:
                scheduler.step()
                continue

            optimizer.zero_grad()
            mu, sigma, mem_new, _, edge_prob = run_model_day(
                model=model,
                paradigm=paradigm,
                x=x,
                static_prop=static_prop,
                memory_logits=memory_logits,
            )
            if use_memory and mem_new is not None:
                memory_logits = mem_new.detach()

            base_loss = compute_prediction_loss(
                pred=mu,
                target=y,
                sigma=sigma,
                mask=m,
                loss_mode=loss_mode,
                alpha=alpha,
                num_pairs=num_pairs,
            )

            reg_sparsity = mu.new_zeros(())
            reg_smooth = mu.new_zeros(())
            reg_div = mu.new_zeros(())
            if edge_prob is not None:
                if edge_reg_sparsity > 0.0:
                    reg_sparsity = edge_prob.mean()
                if edge_reg_diversity > 0.0:
                    node_load = edge_prob.sum(dim=0)
                    reg_div = node_load.var(unbiased=False) / (node_load.mean().pow(2) + 1e-8)
                if edge_reg_smoothness > 0.0 and prev_edge_prob is not None:
                    reg_smooth = ((edge_prob - prev_edge_prob) ** 2).mean()
                prev_edge_prob = edge_prob.detach()
            else:
                prev_edge_prob = None

            loss = (
                base_loss
                + edge_reg_sparsity * reg_sparsity
                + edge_reg_smoothness * reg_smooth
                + edge_reg_diversity * reg_div
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                prev_edge_prob = None
                if use_memory:
                    memory_logits = torch.zeros_like(static_prop)
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            losses.append(float(loss.item()))
            base_losses.append(float(base_loss.item()))
            reg_sparse_vals.append(float(reg_sparsity.item()))
            reg_smooth_vals.append(float(reg_smooth.item()))
            reg_div_vals.append(float(reg_div.item()))

        val = evaluate(
            model=model,
            paradigm=paradigm,
            md=md,
            tensor_cache=tensor_cache,
            indices=md.valid_indices,
            lookback=lookback,
            top_k=top_k,
            positive_only=positive_only,
            signal_threshold=signal_threshold,
            alpha=alpha,
            num_pairs=num_pairs,
            device=device,
            static_prop=static_prop,
            collect_artifacts=False,
        )
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)) if losses else 0.0,
            "train_base_loss": float(np.mean(base_losses)) if base_losses else 0.0,
            "train_reg_sparsity": float(np.mean(reg_sparse_vals)) if reg_sparse_vals else 0.0,
            "train_reg_smoothness": float(np.mean(reg_smooth_vals)) if reg_smooth_vals else 0.0,
            "train_reg_diversity": float(np.mean(reg_div_vals)) if reg_div_vals else 0.0,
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

        if better_by_val(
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
    parser = argparse.ArgumentParser(description="Execute plan ladder for stock ranking on US parity data.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/us_parity"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/us_plan_ladder"))
    parser.add_argument("--markets", type=str, default="US_NASDAQ,US_NYSE")
    parser.add_argument(
        "--paradigms",
        type=str,
        default=(
            "no_graph_temporal,static_graph_sage,learned_sparse_topk_memory,"
            "edge_predictor_topk_memory,learned_sparse_topk_memory_factors"
        ),
    )
    parser.add_argument("--seeds", type=str, default="2023")
    parser.add_argument("--temporal-encoder", type=str, default="tcn", choices=["gru", "tcn", "transformer"])
    parser.add_argument("--static-graph-source", type=str, default="correlation", choices=["none", "correlation", "relation"])
    parser.add_argument("--graph-variant", type=str, default="dtw")
    parser.add_argument("--lookback", type=int, default=32)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--num-pairs", type=int, default=1024)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="onecycle",
        choices=["onecycle", "cosine", "none"],
        help="Learning-rate scheduler to apply per training step.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--portfolio-top-k", type=int, default=5)
    parser.add_argument(
        "--positive-only-portfolio",
        action="store_true",
        help="Select up to top-k stocks only when predicted next-day return is positive; otherwise hold cash.",
    )
    parser.add_argument(
        "--signal-threshold",
        type=float,
        default=0.0,
        help="Trade only when mu / sigma exceeds this threshold.",
    )
    parser.add_argument("--learned-top-k", type=int, default=16)
    parser.add_argument("--memory-decay", type=float, default=0.8)
    parser.add_argument("--static-prior-weight", type=float, default=0.2)
    parser.add_argument("--num-factor-nodes", type=int, default=4)
    parser.add_argument("--uncertainty-eps", type=float, default=1e-4)
    parser.add_argument(
        "--sigma-max",
        type=float,
        default=0.25,
        help="Upper bound for predicted sigma to keep NLL numerically stable across backends.",
    )
    parser.add_argument("--edge-reg-sparsity", type=float, default=1e-4)
    parser.add_argument("--edge-reg-smoothness", type=float, default=1e-3)
    parser.add_argument("--edge-reg-diversity", type=float, default=1e-3)
    parser.add_argument("--corr-threshold", type=float, default=0.30)
    parser.add_argument("--corr-top-k", type=int, default=20)
    parser.add_argument("--corr-min-overlap", type=int, default=20)
    parser.add_argument(
        "--static-sparse-top-k",
        type=int,
        default=0,
        help="If > 0, build an in-memory top-k sparse copy of the static graph and use it instead of the dense copy.",
    )
    parser.add_argument(
        "--use-sparse-static-prop",
        action="store_true",
        help="Store and multiply the original static graph as a sparse matrix without changing its edges or weights.",
    )
    parser.add_argument("--tcn-levels", type=int, default=3)
    parser.add_argument("--tcn-kernel-size", type=int, default=3)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=1)
    parser.add_argument("--transformer-ff-dim", type=int, default=128)
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument(
        "--mps-safe",
        action="store_true",
        help="Apply a conservative preset for MPS: lower LR, tighter sigma cap, and no LR scheduler.",
    )
    parser.add_argument("--no-standardize", action="store_true")
    args = parser.parse_args()

    paradigms = parse_paradigms(args.paradigms)
    seeds = parse_int_list(args.seeds)
    markets = parse_str_list(args.markets)
    if not seeds:
        raise ValueError("No seeds provided.")
    if not markets:
        raise ValueError("No markets provided.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    if args.mps_safe and device.type == "mps":
        args.max_lr = min(args.max_lr, 1e-4)
        args.sigma_max = min(args.sigma_max, 0.05)
        args.scheduler = "none"
        args.patience = max(args.patience, 4)
        print(
            "[preset] Applied MPS-safe settings: "
            f"max_lr={args.max_lr}, sigma_max={args.sigma_max}, "
            f"scheduler={args.scheduler}, patience={args.patience}"
        )
    print(f"Using device: {device}")

    metrics_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    daily_rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    t_start = time.time()

    for market in markets:
        md = build_market_data(
            market=market,
            data_dir=args.data_dir,
            lookback=args.lookback,
            static_graph_source=args.static_graph_source,
            graph_variant=args.graph_variant,
            max_symbols=args.max_symbols,
            corr_threshold=args.corr_threshold,
            corr_top_k=args.corr_top_k,
            corr_min_overlap=args.corr_min_overlap,
        )
        if not args.no_standardize:
            apply_train_standardization(md)
        tensor_cache = build_market_tensor_cache(
            md,
            device,
            static_sparse_top_k=args.static_sparse_top_k,
            use_sparse_static_prop=args.use_sparse_static_prop,
        )

        print(
            f"[data][{market}] symbols={len(md.symbols)} train/valid/test="
            f"{len(md.train_indices)}/{len(md.valid_indices)}/{len(md.test_indices)}"
        )

        for seed in seeds:
            set_seed(seed)
            for paradigm in paradigms:
                print(
                    f"\n[run] market={market} seed={seed} paradigm={paradigm} "
                    f"encoder={args.temporal_encoder}"
                )
                model, meta = train_one(
                    md=md,
                    tensor_cache=tensor_cache,
                    paradigm=paradigm,
                    temporal_encoder=args.temporal_encoder,
                    lookback=args.lookback,
                    hidden_dim=args.hidden_dim,
                    gnn_layers=args.gnn_layers,
                    dropout=args.dropout,
                    alpha=args.alpha,
                    num_pairs=args.num_pairs,
                    max_lr=args.max_lr,
                    scheduler_name=args.scheduler,
                    epochs=args.epochs,
                    patience=args.patience,
                    top_k=args.portfolio_top_k,
                    positive_only=args.positive_only_portfolio,
                    tcn_levels=args.tcn_levels,
                    tcn_kernel_size=args.tcn_kernel_size,
                    transformer_heads=args.transformer_heads,
                    transformer_layers=args.transformer_layers,
                    transformer_ff_dim=args.transformer_ff_dim,
                    signal_threshold=args.signal_threshold,
                    learned_top_k=args.learned_top_k,
                    memory_decay=args.memory_decay,
                    static_prior_weight=args.static_prior_weight,
                    num_factor_nodes=args.num_factor_nodes,
                    uncertainty_eps=args.uncertainty_eps,
                    sigma_max=args.sigma_max,
                    edge_reg_sparsity=args.edge_reg_sparsity,
                    edge_reg_smoothness=args.edge_reg_smoothness,
                    edge_reg_diversity=args.edge_reg_diversity,
                    device=device,
                )
                test = evaluate(
                    model=model,
                    paradigm=paradigm,
                    md=md,
                    tensor_cache=tensor_cache,
                    indices=md.test_indices,
                    lookback=args.lookback,
                    top_k=args.portfolio_top_k,
                    positive_only=args.positive_only_portfolio,
                    signal_threshold=args.signal_threshold,
                    alpha=args.alpha,
                    num_pairs=args.num_pairs,
                    device=device,
                    static_prop=tensor_cache.static_prop,
                )
                metrics_rows.append(
                    {
                        "market": market,
                        "seed": seed,
                        "paradigm": paradigm,
                        "temporal_encoder": args.temporal_encoder,
                        "static_graph_source": args.static_graph_source,
                        "graph_variant": args.graph_variant,
                        "use_sparse_static_prop": args.use_sparse_static_prop,
                        "static_sparse_top_k": args.static_sparse_top_k,
                        "annualized_irr": test["annualized_irr"],
                        "sharpe_ratio": test["sharpe_ratio"],
                        "ic": test["ic"],
                        "icir": test["icir"],
                        "signal_ic": test["signal_ic"],
                        "signal_icir": test["signal_icir"],
                        "mse": test["mse"],
                        "directional_accuracy": test["directional_accuracy"],
                        "turnover": test["turnover"],
                        "edge_density": test["edge_density"],
                        "avg_sigma": test["avg_sigma"],
                        "avg_signal": test["avg_signal"],
                        "avg_selected_count": test["avg_selected_count"],
                        "avg_selected_return": test["avg_selected_return"],
                        "avg_universe_return": test["avg_universe_return"],
                        "avg_selected_return_spread": test["avg_selected_return_spread"],
                        "invested_fraction": test["invested_fraction"],
                        "num_test_days": test["num_days"],
                        "lookback": args.lookback,
                        "hidden_dim": args.hidden_dim,
                        "alpha": args.alpha,
                        "scheduler": args.scheduler,
                        "epochs": args.epochs,
                        "portfolio_top_k": args.portfolio_top_k,
                        "positive_only_portfolio": args.positive_only_portfolio,
                        "signal_threshold": args.signal_threshold,
                        "learned_top_k": args.learned_top_k,
                        "uncertainty_eps": args.uncertainty_eps,
                        "sigma_max": args.sigma_max,
                        "num_factor_nodes": args.num_factor_nodes,
                        "edge_reg_sparsity": args.edge_reg_sparsity,
                        "edge_reg_smoothness": args.edge_reg_smoothness,
                        "edge_reg_diversity": args.edge_reg_diversity,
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
                            "signal_ic": test["daily_signal_ic"][i] if i < len(test["daily_signal_ic"]) else float("nan"),
                            "turnover": test["daily_turnover"][i] if i < len(test["daily_turnover"]) else float("nan"),
                            "edge_density": test["daily_density"][i] if i < len(test["daily_density"]) else float("nan"),
                            "avg_sigma": test["daily_avg_sigma"][i] if i < len(test["daily_avg_sigma"]) else float("nan"),
                            "avg_signal": test["daily_avg_signal"][i] if i < len(test["daily_avg_signal"]) else float("nan"),
                            "selected_count": test["daily_selected_count"][i] if i < len(test["daily_selected_count"]) else float("nan"),
                            "selected_return_1d": test["daily_selected_return"][i] if i < len(test["daily_selected_return"]) else float("nan"),
                            "universe_return_1d": test["daily_universe_return"][i] if i < len(test["daily_universe_return"]) else float("nan"),
                            "selected_return_spread_1d": test["daily_selected_return_spread"][i] if i < len(test["daily_selected_return_spread"]) else float("nan"),
                        }
                    )
                for row in test["selection_rows"]:
                    selection_rows.append(
                        {
                            "market": market,
                            "seed": seed,
                            "paradigm": paradigm,
                            **row,
                        }
                    )

    metrics_df = pd.DataFrame(metrics_rows)
    history_df = pd.DataFrame(history_rows)
    daily_df = pd.DataFrame(daily_rows)
    selections_df = pd.DataFrame(selection_rows)
    metrics_df.to_csv(args.out_dir / "metrics.csv", index=False)
    history_df.to_csv(args.out_dir / "training_history.csv", index=False)
    daily_df.to_csv(args.out_dir / "daily_metrics.csv", index=False)
    selections_df.to_csv(args.out_dir / "daily_selections.csv", index=False)

    summary = {
        "config": {
            "markets": markets,
            "seeds": seeds,
            "paradigms": paradigms,
            "temporal_encoder": args.temporal_encoder,
            "static_graph_source": args.static_graph_source,
            "graph_variant": args.graph_variant,
            "use_sparse_static_prop": args.use_sparse_static_prop,
            "static_sparse_top_k": args.static_sparse_top_k,
            "lookback": args.lookback,
            "hidden_dim": args.hidden_dim,
            "gnn_layers": args.gnn_layers,
            "dropout": args.dropout,
            "alpha": args.alpha,
            "num_pairs": args.num_pairs,
            "max_lr": args.max_lr,
            "scheduler": args.scheduler,
            "epochs": args.epochs,
            "patience": args.patience,
            "portfolio_top_k": args.portfolio_top_k,
            "positive_only_portfolio": args.positive_only_portfolio,
            "signal_threshold": args.signal_threshold,
            "learned_top_k": args.learned_top_k,
            "memory_decay": args.memory_decay,
            "static_prior_weight": args.static_prior_weight,
            "num_factor_nodes": args.num_factor_nodes,
            "uncertainty_eps": args.uncertainty_eps,
            "sigma_max": args.sigma_max,
            "edge_reg_sparsity": args.edge_reg_sparsity,
            "edge_reg_smoothness": args.edge_reg_smoothness,
            "edge_reg_diversity": args.edge_reg_diversity,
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
            "mps_safe": args.mps_safe,
            "standardized": not args.no_standardize,
        },
        "rows": int(len(metrics_df)),
        "elapsed_seconds": float(time.time() - t_start),
    }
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
                signal_ic_mean=("signal_ic", "mean"),
                signal_ic_std=("signal_ic", "std"),
                signal_icir_mean=("signal_icir", "mean"),
                signal_icir_std=("signal_icir", "std"),
                directional_accuracy_mean=("directional_accuracy", "mean"),
                directional_accuracy_std=("directional_accuracy", "std"),
                turnover_mean=("turnover", "mean"),
                turnover_std=("turnover", "std"),
                edge_density_mean=("edge_density", "mean"),
                edge_density_std=("edge_density", "std"),
                avg_sigma_mean=("avg_sigma", "mean"),
                avg_sigma_std=("avg_sigma", "std"),
                avg_signal_mean=("avg_signal", "mean"),
                avg_signal_std=("avg_signal", "std"),
                avg_selected_count_mean=("avg_selected_count", "mean"),
                avg_selected_count_std=("avg_selected_count", "std"),
                avg_selected_return_mean=("avg_selected_return", "mean"),
                avg_selected_return_std=("avg_selected_return", "std"),
                avg_universe_return_mean=("avg_universe_return", "mean"),
                avg_universe_return_std=("avg_universe_return", "std"),
                avg_selected_return_spread_mean=("avg_selected_return_spread", "mean"),
                avg_selected_return_spread_std=("avg_selected_return_spread", "std"),
                invested_fraction_mean=("invested_fraction", "mean"),
                invested_fraction_std=("invested_fraction", "std"),
                runs=("annualized_irr", "count"),
            )
            .reset_index()
        )
        agg.to_csv(args.out_dir / "metrics_summary.csv", index=False)
        summary["aggregate"] = agg.to_dict(orient="records")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Metrics ===")
    if metrics_df.empty:
        print("No metrics produced.")
    else:
        print(metrics_df.to_string(index=False))
    print(f"\nWrote outputs to: {args.out_dir}")


if __name__ == "__main__":
    main()
