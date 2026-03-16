#!/usr/bin/env python3
"""Quick plan-ladder variant with a gated static-graph GraphSAGE model.

This keeps the original no-graph temporal baseline and adds a stronger static
graph model that:
1) preserves the raw temporal embedding,
2) uses richer neighborhood aggregation,
3) fuses temporal and graph states with a learned gate,
4) averages intermediate graph states via a JK-style readout.
"""

from __future__ import annotations

import argparse
import json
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


PARADIGM_SPECS: dict[str, dict[str, Any]] = {
    "no_graph_temporal": {"kind": "no_graph"},
    "static_graph_sage": {"kind": "static_graph"},
    "static_graph_sage_gated": {"kind": "static_graph"},
    "static_graph_sage_mixhop": {"kind": "static_graph"},
    "static_graph_sage_teleport": {"kind": "static_graph"},
}


class GraphSAGEGatedLayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.msg_lin = nn.Linear(3 * dim, dim)
        self.upd_lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        agg = torch.matmul(prop, h)
        delta = agg - h
        msg = torch.cat([h, agg, delta], dim=-1)
        msg = F.gelu(self.msg_lin(msg))
        msg = F.dropout(msg, p=self.dropout, training=self.training)
        msg = self.upd_lin(msg)
        return self.norm(h + msg)


class StaticGraphSAGEGatedModel(nn.Module):
    def __init__(self, encoder: tpl.TemporalEncoder, hidden_dim: int, dropout: float, layers: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.layers = nn.ModuleList([GraphSAGEGatedLayer(hidden_dim, dropout=dropout) for _ in range(layers)])
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h0 = self.encoder(x_seq)
        h = h0
        states = [h0]
        for layer in self.layers:
            h = layer(h, static_prop)
            states.append(h)
        jk = torch.stack(states, dim=0).mean(dim=0)
        gate = self.fuse_gate(torch.cat([h0, jk], dim=-1))
        fused = gate * h0 + (1.0 - gate) * jk
        pred = self.head(fused).squeeze(-1)
        density = tpl.graph_density(static_prop)
        return pred, None, density


class MixHopSAGELayer(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.lin = nn.Linear(3 * dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        hop1 = torch.matmul(prop, h)
        hop2 = torch.matmul(prop, hop1)
        z = torch.cat([h, hop1, hop2], dim=-1)
        z = F.gelu(self.lin(z))
        z = F.dropout(z, p=self.dropout, training=self.training)
        return self.norm(h + z)


class StaticGraphSAGEMixHopModel(nn.Module):
    def __init__(self, encoder: tpl.TemporalEncoder, hidden_dim: int, dropout: float, layers: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.layers = nn.ModuleList([MixHopSAGELayer(hidden_dim, dropout=dropout) for _ in range(layers)])
        self.fuse_gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h0 = self.encoder(x_seq)
        h = h0
        states = [h0]
        for layer in self.layers:
            h = layer(h, static_prop)
            states.append(h)
        graph_state = torch.stack(states[1:], dim=0).mean(dim=0) if len(states) > 1 else h0
        gate = self.fuse_gate(torch.cat([h0, graph_state], dim=-1))
        fused = gate * h0 + (1.0 - gate) * graph_state
        pred = self.head(fused).squeeze(-1)
        density = tpl.graph_density(static_prop)
        return pred, None, density


class StaticGraphSAGETeleportModel(nn.Module):
    def __init__(self, encoder: tpl.TemporalEncoder, hidden_dim: int, dropout: float, layers: int, teleport: float = 0.2) -> None:
        super().__init__()
        self.encoder = encoder
        self.layers = nn.ModuleList([GraphSAGEGatedLayer(hidden_dim, dropout=dropout) for _ in range(layers)])
        self.teleport = teleport
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, static_prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, float]:
        h0 = self.encoder(x_seq)
        h = h0
        for layer in self.layers:
            h = layer(h, static_prop)
            h = self.teleport * h0 + (1.0 - self.teleport) * h
        pred = self.head(h).squeeze(-1)
        density = tpl.graph_density(static_prop)
        return pred, None, density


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
) -> nn.Module:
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
    if paradigm == "no_graph_temporal":
        return tpl.NoGraphTemporalModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout)
    if paradigm == "static_graph_sage":
        return tpl.StaticGraphSAGEModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout, layers=gnn_layers)
    if paradigm == "static_graph_sage_gated":
        return StaticGraphSAGEGatedModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout, layers=gnn_layers)
    if paradigm == "static_graph_sage_mixhop":
        return StaticGraphSAGEMixHopModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout, layers=gnn_layers)
    if paradigm == "static_graph_sage_teleport":
        return StaticGraphSAGETeleportModel(encoder=encoder, hidden_dim=hidden_dim, dropout=dropout, layers=gnn_layers)
    raise ValueError(f"Unsupported paradigm: {paradigm}")


def run_model_day(
    model: nn.Module,
    paradigm: str,
    x: torch.Tensor,
    static_prop: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    pred, _, density = model(x, static_prop)  # type: ignore[misc]
    return pred, density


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

            pred, density = run_model_day(model=model, paradigm=paradigm, x=x, static_prop=static_prop)
            mse = ((pred[m] - y[m]) ** 2).mean()
            hinge = tpl.pairwise_hinge(pred, y, m, num_pairs=num_pairs)
            loss = mse + alpha * hinge
            losses.append(float(loss.item()))
            mses.append(float(mse.item()))
            day_density.append(float(density))

            p = pred[m].detach().cpu().numpy()
            yy = y[m].detach().cpu().numpy()
            day_diracc.append(float((np.sign(p) == np.sign(yy)).mean()))

            local_idx = tpl.select_portfolio_indices(p, top_k=top_k, positive_only=positive_only)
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

    dr = np.array(day_returns, dtype=np.float64)
    ic_arr = np.array([x for x in day_ic if not np.isnan(x)], dtype=np.float64)
    ic_mean = float(np.mean(ic_arr)) if ic_arr.size > 0 else 0.0
    ic_std = float(np.std(ic_arr, ddof=1)) if ic_arr.size > 1 else 0.0
    icir = float(ic_mean / ic_std) if ic_std > 1e-12 else 0.0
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
        "num_days": int(len(day_returns)),
        "dates": day_dates,
        "daily_returns": day_returns,
        "daily_ic": day_ic,
        "daily_turnover": day_turnover,
        "daily_density": day_density,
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
    ).to(device)

    static_prop = torch.tensor(md.static_prop, dtype=torch.float32, device=device)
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
            pred, _ = run_model_day(model=model, paradigm=paradigm, x=x, static_prop=static_prop)
            mse = ((pred[m] - y[m]) ** 2).mean()
            hinge = tpl.pairwise_hinge(pred, y, m, num_pairs=num_pairs)
            loss = mse + alpha * hinge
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
    parser = argparse.ArgumentParser(description="Train quick gated GraphSAGE vs no-graph temporal.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed/us_parity"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/us_plan_ladder_graphsage_gated"))
    parser.add_argument("--markets", type=str, default="US_NASDAQ,US_NYSE")
    parser.add_argument(
        "--paradigms",
        type=str,
        default="no_graph_temporal,static_graph_sage,static_graph_sage_gated,static_graph_sage_mixhop,static_graph_sage_teleport",
    )
    parser.add_argument("--seeds", type=str, default="2023,2024")
    parser.add_argument("--temporal-encoder", type=str, default="tcn", choices=["gru", "tcn", "transformer"])
    parser.add_argument("--static-graph-source", type=str, default="correlation", choices=["none", "correlation", "relation"])
    parser.add_argument("--graph-variant", type=str, default="dtw")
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
                )
                static_prop = torch.tensor(md.static_prop, dtype=torch.float32, device=device)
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
                        "num_test_days": test["num_days"],
                        "lookback": args.lookback,
                        "hidden_dim": args.hidden_dim,
                        "alpha": args.alpha,
                        "epochs": args.epochs,
                        "portfolio_top_k": args.portfolio_top_k,
                        "positive_only_portfolio": args.positive_only_portfolio,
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
    print("Saved gated GraphSAGE experiment to", args.out_dir)


if __name__ == "__main__":
    main()
