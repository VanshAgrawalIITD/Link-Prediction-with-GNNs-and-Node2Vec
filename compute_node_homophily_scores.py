#!/usr/bin/env python3
"""Compute per-node homophily scores on Citeseer."""

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import remove_self_loops, to_undirected

from exercise1_partA import prepare_split


def build_adj_lists(num_nodes: int, edge_index: torch.Tensor) -> List[Set[int]]:
    adj = [set() for _ in range(num_nodes)]
    src, dst = edge_index
    for u, v in zip(src.tolist(), dst.tolist()):
        if u == v:
            continue
        adj[u].add(v)
        adj[v].add(u)
    return adj


def per_node_label_homophily(y: torch.Tensor, adj: List[Set[int]]) -> Tuple[List[int], List[float]]:
    degrees: List[int] = []
    scores: List[float] = []
    for v, neigh in enumerate(adj):
        deg = len(neigh)
        degrees.append(deg)
        if deg == 0:
            scores.append(float("nan"))
            continue
        same = 0
        yv = int(y[v].item())
        for u in neigh:
            if int(y[u].item()) == yv:
                same += 1
        scores.append(same / deg)
    return degrees, scores


def finite_stats(values: Iterable[float]) -> Dict[str, float]:
    vals = torch.tensor([v for v in values if v == v], dtype=torch.float64)
    if vals.numel() == 0:
        return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
    return {
        "mean": float(vals.mean().item()),
        "std": float(vals.std(unbiased=False).item()),
        "min": float(vals.min().item()),
        "max": float(vals.max().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute per-node homophily scores for Citeseer.")
    parser.add_argument("--root", type=str, default="data/Planetoid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument(
        "--output-csv",
        type=str,
        default="analysis_outputs/citeseer_node_homophily_scores.csv",
    )
    args = parser.parse_args()

    dataset = Planetoid(root=args.root, name="Citeseer")
    data = dataset[0]
    edge_index_full, _ = remove_self_loops(data.edge_index)
    edge_index_full = to_undirected(edge_index_full, num_nodes=data.num_nodes)
    adj_full = build_adj_lists(data.num_nodes, edge_index_full)

    split = prepare_split(
        root=args.root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    train_edge_index = split["train_data"].edge_index
    adj_train = build_adj_lists(data.num_nodes, train_edge_index)

    deg_full, score_full = per_node_label_homophily(data.y, adj_full)
    deg_train, score_train = per_node_label_homophily(data.y, adj_train)

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "node_id",
                "label",
                "degree_full",
                "homophily_full",
                "heterophily_full",
                "degree_train",
                "homophily_train",
                "heterophily_train",
            ]
        )
        for node_id in range(data.num_nodes):
            hf = score_full[node_id]
            ht = score_train[node_id]
            writer.writerow(
                [
                    node_id,
                    int(data.y[node_id].item()),
                    deg_full[node_id],
                    hf,
                    (1.0 - hf) if hf == hf else float("nan"),
                    deg_train[node_id],
                    ht,
                    (1.0 - ht) if ht == ht else float("nan"),
                ]
            )

    stats_full = finite_stats(score_full)
    stats_train = finite_stats(score_train)

    full_high = sum(1 for v in score_full if v == v and v >= 0.7)
    full_low = sum(1 for v in score_full if v == v and v <= 0.3)
    train_high = sum(1 for v in score_train if v == v and v >= 0.7)
    train_low = sum(1 for v in score_train if v == v and v <= 0.3)

    print(f"Saved node-level scores to: {out_path.resolve()}")
    print(f"num_nodes={data.num_nodes}")
    print(
        "full_graph_homophily_stats "
        f"mean={stats_full['mean']:.4f} std={stats_full['std']:.4f} "
        f"min={stats_full['min']:.4f} max={stats_full['max']:.4f}"
    )
    print(
        "train_graph_homophily_stats "
        f"mean={stats_train['mean']:.4f} std={stats_train['std']:.4f} "
        f"min={stats_train['min']:.4f} max={stats_train['max']:.4f}"
    )
    print(
        f"full_graph_count(h>=0.7)={full_high}, full_graph_count(h<=0.3)={full_low}"
    )
    print(
        f"train_graph_count(h>=0.7)={train_high}, train_graph_count(h<=0.3)={train_low}"
    )


if __name__ == "__main__":
    main()
