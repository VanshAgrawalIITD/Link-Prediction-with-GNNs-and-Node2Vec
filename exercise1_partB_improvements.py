#!/usr/bin/env python3
"""Evaluate practical methods to improve Part B GNN link prediction."""

import argparse
import copy
import json
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import dropout_edge

from exercise1_partA import prepare_split


class ProgressBar:
    def __init__(self, total: int, desc: str, enabled: bool = True, width: int = 30):
        self.total = max(int(total), 1)
        self.desc = desc
        self.enabled = enabled
        self.width = width
        self.current = 0
        self.start = time.perf_counter()
        self.last_render = 0.0
        self.closed = False
        if self.enabled:
            self._render(force=True)

    def update(self, step: int = 1, suffix: str = "") -> None:
        if not self.enabled or self.closed:
            return
        self.current = min(self.total, self.current + step)
        self._render(suffix=suffix, force=False)
        if self.current >= self.total:
            self.close()

    def _render(self, suffix: str = "", force: bool = False) -> None:
        now = time.perf_counter()
        if not force and (now - self.last_render) < 0.1 and self.current < self.total:
            return
        self.last_render = now

        frac = self.current / self.total
        filled = int(self.width * frac)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = now - self.start
        eta_text = ""
        if self.current > 0 and self.current < self.total:
            eta = elapsed / self.current * (self.total - self.current)
            eta_text = f" eta {eta:.1f}s"
        suffix_text = f" {suffix}" if suffix else ""
        line = (
            f"\r{self.desc} [{bar}] {self.current}/{self.total} "
            f"({frac * 100:5.1f}%)" + eta_text + suffix_text
        )
        sys.stdout.write(line)
        sys.stdout.flush()

    def close(self) -> None:
        if not self.enabled or self.closed:
            return
        self.closed = True
        sys.stdout.write("\n")
        sys.stdout.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_seeds(seed_text: str) -> List[int]:
    seeds = [int(x.strip()) for x in seed_text.split(",") if x.strip()]
    if len(seeds) < 3:
        raise ValueError("Provide at least 3 seeds, e.g. '42,43,44'.")
    return seeds


def summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


class MLPDecoder(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_label_index
        pair = torch.cat([z[src], z[dst]], dim=-1)
        return self.net(pair).view(-1)


class GCNEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GraphSAGEEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class GATEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float, heads: int):
        super().__init__()
        self.conv1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


class LinkPredictor(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
        node_scores: torch.Tensor = None,
    ) -> torch.Tensor:
        z = self.encoder(x, edge_index)
        if node_scores is not None:
            z = torch.cat([z, node_scores], dim=-1)
        return self.decoder(z, edge_label_index)


@dataclass
class MethodConfig:
    name: str
    encoder_type: str
    hidden_dim: int
    emb_dim: int
    decoder_hidden_dim: int
    lr: float
    weight_decay: float
    epochs: int
    dropout: float = 0.0
    edge_dropout: float = 0.0
    gat_heads: int = 4
    use_hscore: bool = False


def build_encoder(cfg: MethodConfig, in_dim: int) -> nn.Module:
    if cfg.encoder_type == "gcn":
        return GCNEncoder(in_dim, cfg.hidden_dim, cfg.emb_dim, cfg.dropout)
    if cfg.encoder_type == "sage":
        return GraphSAGEEncoder(in_dim, cfg.hidden_dim, cfg.emb_dim, cfg.dropout)
    if cfg.encoder_type == "gat":
        return GATEncoder(in_dim, cfg.hidden_dim, cfg.emb_dim, cfg.dropout, cfg.gat_heads)
    raise ValueError(f"Unsupported encoder_type: {cfg.encoder_type}")


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data: torch.nn.Module,
    device: torch.device,
    node_scores: torch.Tensor = None,
) -> Dict[str, float]:
    model.eval()
    logits = model(
        data.x.to(device),
        data.edge_index.to(device),
        data.edge_label_index.to(device),
        node_scores=node_scores,
    )
    y_true = data.edge_label.cpu().numpy()
    y_prob = torch.sigmoid(logits).cpu().numpy()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
    }


def compute_feature_homophily_scores(
    x: torch.Tensor, edge_index: torch.Tensor
) -> torch.Tensor:
    x_norm = F.normalize(x, p=2, dim=1, eps=1e-12)
    src, dst = edge_index
    sim = torch.sum(x_norm[src] * x_norm[dst], dim=1)
    num_nodes = x.size(0)

    deg = torch.zeros(num_nodes, device=x.device)
    deg.index_add_(0, src, torch.ones_like(sim))
    sum_sim = torch.zeros(num_nodes, device=x.device)
    sum_sim.index_add_(0, src, sim)

    mean_sim = torch.zeros(num_nodes, device=x.device)
    mask = deg > 0
    mean_sim[mask] = sum_sim[mask] / deg[mask]
    score = ((mean_sim + 1.0) * 0.5).clamp(0.0, 1.0)
    return score.unsqueeze(1)


def train_one_seed(
    cfg: MethodConfig,
    seed: int,
    root: str,
    train_ratio: float,
    val_ratio: float,
    device: torch.device,
    show_progress: bool = True,
) -> Dict[str, float]:
    set_seed(seed)
    split = prepare_split(root=root, train_ratio=train_ratio, val_ratio=val_ratio, seed=seed)
    train_data = split["train_data"]
    val_data = split["val_data"]
    test_data = split["test_data"]

    encoder = build_encoder(cfg, in_dim=train_data.x.size(-1))
    decoder_emb_dim = cfg.emb_dim + (1 if cfg.use_hscore else 0)
    decoder = MLPDecoder(decoder_emb_dim, cfg.decoder_hidden_dim)
    model = LinkPredictor(encoder, decoder).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    x = train_data.x.to(device)
    base_edge_index = train_data.edge_index.to(device)
    edge_label_index = train_data.edge_label_index.to(device)
    edge_label = train_data.edge_label.to(device)

    best_val_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    node_scores = None
    if cfg.use_hscore:
        node_scores = compute_feature_homophily_scores(x, base_edge_index)

    t0 = time.perf_counter()
    epoch_bar = ProgressBar(
        cfg.epochs, f"{cfg.name} seed {seed} epochs", enabled=show_progress
    )
    for _ in range(cfg.epochs):
        model.train()
        optimizer.zero_grad()
        if cfg.edge_dropout > 0:
            edge_index, _ = dropout_edge(
                base_edge_index, p=cfg.edge_dropout, force_undirected=True, training=True
            )
        else:
            edge_index = base_edge_index
        logits = model(x, edge_index, edge_label_index, node_scores=node_scores)
        loss = criterion(logits, edge_label)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate(model, val_data, device, node_scores=node_scores)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = copy.deepcopy(model.state_dict())
        epoch_bar.update()
    epoch_bar.close()

    elapsed = time.perf_counter() - t0

    model.load_state_dict(best_state)
    val_metrics = evaluate(model, val_data, device, node_scores=node_scores)
    test_metrics = evaluate(model, test_data, device, node_scores=node_scores)
    return {
        "seed": seed,
        "val_auc": val_metrics["auc"],
        "val_ap": val_metrics["ap"],
        "test_auc": test_metrics["auc"],
        "test_ap": test_metrics["ap"],
        "train_seconds": float(elapsed),
        "hscore_mean": float(node_scores.mean().item()) if node_scores is not None else None,
        "hscore_std": float(node_scores.std(unbiased=False).item()) if node_scores is not None else None,
    }


def evaluate_method(
    cfg: MethodConfig,
    seeds: List[int],
    root: str,
    train_ratio: float,
    val_ratio: float,
    device: torch.device,
    show_progress: bool = True,
) -> Dict[str, object]:
    rows = []
    seed_bar = ProgressBar(len(seeds), f"{cfg.name} seeds", enabled=show_progress)
    for seed in seeds:
        row = train_one_seed(
            cfg, seed, root, train_ratio, val_ratio, device, show_progress=show_progress
        )
        rows.append(row)
        print(
            f"[{cfg.name}] seed={seed}: "
            f"val_auc={row['val_auc']:.4f}, val_ap={row['val_ap']:.4f}, "
            f"test_auc={row['test_auc']:.4f}, test_ap={row['test_ap']:.4f}, "
            f"time={row['train_seconds']:.2f}s"
        )
        if row["hscore_mean"] is not None:
            print(
                f"[{cfg.name}] seed={seed}: "
                f"hscore_mean={row['hscore_mean']:.4f}, hscore_std={row['hscore_std']:.4f}"
            )
        seed_bar.update(suffix=f"last={seed}")
    seed_bar.close()

    return {
        "config": asdict(cfg),
        "per_seed": rows,
        "aggregate": {
            "val_auc": summarize([r["val_auc"] for r in rows]),
            "val_ap": summarize([r["val_ap"] for r in rows]),
            "test_auc": summarize([r["test_auc"] for r in rows]),
            "test_ap": summarize([r["test_ap"] for r in rows]),
            "train_seconds": summarize([r["train_seconds"] for r in rows]),
        },
    }


def improvement_vs_baseline(
    baseline: Dict[str, object],
    other: Dict[str, object],
) -> Dict[str, float]:
    b_auc = baseline["aggregate"]["test_auc"]["mean"]
    b_ap = baseline["aggregate"]["test_ap"]["mean"]
    b_t = baseline["aggregate"]["train_seconds"]["mean"]
    o_auc = other["aggregate"]["test_auc"]["mean"]
    o_ap = other["aggregate"]["test_ap"]["mean"]
    o_t = other["aggregate"]["train_seconds"]["mean"]
    return {
        "delta_test_auc": float(o_auc - b_auc),
        "delta_test_ap": float(o_ap - b_ap),
        "runtime_ratio_vs_baseline": float(o_t / b_t) if b_t > 0 else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate methods to improve Part B GNN link prediction.")
    parser.add_argument("--root", type=str, default="data/Planetoid")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--output-json", type=str, default="analysis_outputs/partB_improvements.json")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    show_progress = not args.no_progress
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, seeds={seeds}")

    methods = [
        MethodConfig(
            name="baseline_gcn",
            encoder_type="gcn",
            hidden_dim=64,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=1e-2,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.0,
            edge_dropout=0.0,
        ),
        MethodConfig(
            name="gcn_dropout",
            encoder_type="gcn",
            hidden_dim=64,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=1e-2,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.3,
            edge_dropout=0.1,
        ),
        MethodConfig(
            name="gcn_dropout_hscore",
            encoder_type="gcn",
            hidden_dim=64,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=1e-2,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.3,
            edge_dropout=0.1,
            use_hscore=True,
        ),
        MethodConfig(
            name="graphsage_dropout",
            encoder_type="sage",
            hidden_dim=64,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=5e-3,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.3,
            edge_dropout=0.1,
        ),
        MethodConfig(
            name="gat_multihead",
            encoder_type="gat",
            hidden_dim=16,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=5e-3,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.4,
            edge_dropout=0.0,
            gat_heads=4,
        ),
        MethodConfig(
            name="gat_multihead_hscore",
            encoder_type="gat",
            hidden_dim=16,
            emb_dim=64,
            decoder_hidden_dim=64,
            lr=5e-3,
            weight_decay=5e-4,
            epochs=200,
            dropout=0.4,
            edge_dropout=0.0,
            gat_heads=4,
            use_hscore=True,
        ),
    ]

    results: Dict[str, object] = {"setup": {"device": str(device), "seeds": seeds}, "methods": {}}
    method_bar = ProgressBar(len(methods), "Methods", enabled=show_progress)
    for method in methods:
        print(f"\nRunning method: {method.name}")
        method_result = evaluate_method(
            method,
            seeds,
            args.root,
            args.train_ratio,
            args.val_ratio,
            device,
            show_progress=show_progress,
        )
        results["methods"][method.name] = method_result
        method_bar.update(suffix=f"done={method.name}")
    method_bar.close()

    baseline = results["methods"]["baseline_gcn"]
    improvements: Dict[str, Dict[str, float]] = {}
    for name, res in results["methods"].items():
        if name == "baseline_gcn":
            continue
        improvements[name] = improvement_vs_baseline(baseline, res)
    results["improvements_vs_baseline"] = improvements

    ranking = sorted(
        results["methods"].items(),
        key=lambda kv: (
            kv[1]["aggregate"]["test_auc"]["mean"],
            kv[1]["aggregate"]["test_ap"]["mean"],
        ),
        reverse=True,
    )
    results["ranking_by_test_auc"] = [name for name, _ in ranking]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))

    print("\nRanking by test AUC:")
    for rank, (name, res) in enumerate(ranking, 1):
        auc = res["aggregate"]["test_auc"]["mean"]
        ap = res["aggregate"]["test_ap"]["mean"]
        sec = res["aggregate"]["train_seconds"]["mean"]
        print(f"{rank}. {name}: test_auc={auc:.4f}, test_ap={ap:.4f}, time={sec:.2f}s")
    print(f"\nSaved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
