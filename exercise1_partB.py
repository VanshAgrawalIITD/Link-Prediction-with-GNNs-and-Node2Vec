#!/usr/bin/env python3
"""Exercise 1 Part B: GNN-based link prediction with an MLP decoder."""

import argparse
import copy
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch_geometric.nn import GCNConv

from exercise1_partA import prepare_split


class GCNEncoder(nn.Module):
    """2-layer GCN encoder that maps node features to node embeddings."""

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


class MLPDecoder(nn.Module):
    """Predicts link logits from concatenated endpoint embeddings."""

    def __init__(self, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z: torch.Tensor, edge_label_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_label_index
        pair_emb = torch.cat([z[src], z[dst]], dim=-1)
        return self.mlp(pair_emb).view(-1)


class LinkPredictor(nn.Module):
    """End-to-end model: GCN encoder + MLP decoder."""

    def __init__(
        self,
        in_channels: int,
        gnn_hidden_channels: int,
        emb_dim: int,
        decoder_hidden_dim: int,
    ):
        super().__init__()
        self.encoder = GCNEncoder(in_channels, gnn_hidden_channels, emb_dim)
        self.decoder = MLPDecoder(emb_dim, decoder_hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_label_index: torch.Tensor,
    ) -> torch.Tensor:
        z = self.encoder(x, edge_index)
        return self.decoder(z, edge_label_index)


@torch.no_grad()
def evaluate(model: nn.Module, data: torch.nn.Module, device: torch.device) -> Dict[str, float]:
    model.eval()
    logits = model(
        data.x.to(device),
        data.edge_index.to(device),
        data.edge_label_index.to(device),
    )
    y_true = data.edge_label.cpu().numpy()
    y_prob = torch.sigmoid(logits).cpu().numpy()

    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "ap": float(average_precision_score(y_true, y_prob)),
    }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_seed(args: argparse.Namespace, seed: int, device: torch.device) -> Dict[str, float]:
    set_seed(seed)
    split = prepare_split(root=args.root, train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=seed)

    train_data = split["train_data"]
    val_data = split["val_data"]
    test_data = split["test_data"]

    model = LinkPredictor(
        in_channels=train_data.x.size(-1),
        gnn_hidden_channels=args.gnn_hidden_channels,
        emb_dim=args.emb_dim,
        decoder_hidden_dim=args.decoder_hidden_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    x = train_data.x.to(device)
    edge_index = train_data.edge_index.to(device)
    edge_label_index = train_data.edge_label_index.to(device)
    edge_label = train_data.edge_label.to(device)

    for _ in range(args.epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x, edge_index, edge_label_index)
        loss = criterion(logits, edge_label)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate(model, val_data, device)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)

    val_metrics = evaluate(model, val_data, device)
    test_metrics = evaluate(model, test_data, device)

    return {
        "seed": seed,
        "val_auc": val_metrics["auc"],
        "val_ap": val_metrics["ap"],
        "test_auc": test_metrics["auc"],
        "test_ap": test_metrics["ap"],
    }


def parse_seeds(seed_text: str) -> List[int]:
    seeds = [int(s.strip()) for s in seed_text.split(",") if s.strip()]
    if len(seeds) < 3:
        raise ValueError("Please provide at least 3 seeds (e.g. '42,43,44').")
    return seeds


def summarize(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def main() -> None:
    parser = argparse.ArgumentParser(description="Part B: GNN link prediction with MLP decoder")
    parser.add_argument("--root", type=str, default="data/Planetoid")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)

    parser.add_argument("--gnn-hidden-channels", type=int, default=64)
    parser.add_argument("--emb-dim", type=int, default=64)
    parser.add_argument("--decoder-hidden-dim", type=int, default=64)

    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", type=str, default="42,43,44")

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = parse_seeds(args.seeds)

    print("Part B: GNN-based link prediction")
    print("Encoder: 2-layer GCN")
    print(
        f"  in_channels -> {args.gnn_hidden_channels} -> {args.emb_dim}, "
        "ReLU"
    )
    print("Decoder: MLP on concatenated node embeddings")
    print(
        f"  input = [z_u || z_v] (size {2 * args.emb_dim}) -> "
        f"{args.decoder_hidden_dim} -> 1 logit"
    )
    print("Loss: BCEWithLogitsLoss")
    print(
        f"Training hyperparameters: lr={args.lr}, weight_decay={args.weight_decay}, "
        f"epochs={args.epochs}, seeds={seeds}, device={device}"
    )
    print()

    rows = []
    for seed in seeds:
        row = train_one_seed(args, seed, device)
        rows.append(row)
        print(
            f"Seed {seed}: "
            f"Val AUC={row['val_auc']:.4f}, Val AP={row['val_ap']:.4f}, "
            f"Test AUC={row['test_auc']:.4f}, Test AP={row['test_ap']:.4f}"
        )

    val_auc_summary = summarize([r["val_auc"] for r in rows])
    val_ap_summary = summarize([r["val_ap"] for r in rows])
    test_auc_summary = summarize([r["test_auc"] for r in rows])
    test_ap_summary = summarize([r["test_ap"] for r in rows])

    print("\nAveraged over seeds")
    print(
        f"Val AUC: {val_auc_summary['mean']:.4f} +/- {val_auc_summary['std']:.4f}"
    )
    print(f"Val AP:  {val_ap_summary['mean']:.4f} +/- {val_ap_summary['std']:.4f}")
    print(
        f"Test AUC: {test_auc_summary['mean']:.4f} +/- {test_auc_summary['std']:.4f}"
    )
    print(f"Test AP:  {test_ap_summary['mean']:.4f} +/- {test_ap_summary['std']:.4f}")


if __name__ == "__main__":
    main()
