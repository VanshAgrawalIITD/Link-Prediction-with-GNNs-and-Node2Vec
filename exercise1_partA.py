#!/usr/bin/env python3
"""Simple Citeseer link-prediction split for Exercise 1 Part A."""

import argparse
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import remove_self_loops, to_undirected


def _enable_torch_load_compat() -> None:
    """Keep torch_geometric dataset loading working on PyTorch 2.6+."""
    original_torch_load = torch.load

    def torch_load_compat(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        loaded = original_torch_load(*args, **kwargs)
        if isinstance(loaded, dict) and "data" in loaded and "slices" in loaded:
            return loaded["data"], loaded["slices"]
        if isinstance(loaded, (list, tuple)) and len(loaded) >= 2:
            return loaded[0], loaded[1]
        return loaded

    torch.load = torch_load_compat


def get_unique_undirected_edges(edge_index):
    edges = set()
    row, col = edge_index
    for u, v in zip(row.tolist(), col.tolist()):
        if u == v:
            continue
        if u > v:
            u, v = v, u
        edges.add((u, v))
    return list(edges)


def make_bidirectional_edge_index(edge_list):
    pairs = []
    for u, v in edge_list:
        pairs.append([u, v])
        pairs.append([v, u])
    if len(pairs) == 0:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def sample_negatives(num_nodes, how_many, true_edges, used_negatives, generator):
    neg_edges = []
    while len(neg_edges) < how_many:
        u, v = torch.randint(0, num_nodes, (2,), generator=generator).tolist()
        if u == v:
            continue
        if u > v:
            u, v = v, u
        pair = (u, v)
        if pair in true_edges:
            continue
        if pair in used_negatives:
            continue
        used_negatives.add(pair)
        neg_edges.append(pair)
    return neg_edges


def make_labels(pos_edges, neg_edges):
    all_edges = pos_edges + neg_edges
    edge_label_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
    edge_label = torch.cat(
        [
            torch.ones(len(pos_edges), dtype=torch.float),
            torch.zeros(len(neg_edges), dtype=torch.float),
        ]
    )
    return edge_label_index, edge_label


def prepare_split(root="data/Planetoid", train_ratio=0.8, val_ratio=0.1, seed=42):
    _enable_torch_load_compat()
    dataset = Planetoid(root=root, name="Citeseer")
    data = dataset[0]
    if isinstance(data, dict):
        data = Data.from_dict(data)

    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)
    pos_edges = get_unique_undirected_edges(edge_index)

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(pos_edges), generator=g).tolist()
    pos_edges = [pos_edges[i] for i in order]

    n_total = len(pos_edges)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_pos = pos_edges[:n_train]
    val_pos = pos_edges[n_train : n_train + n_val]
    test_pos = pos_edges[n_train + n_val :]

    true_edges = set(pos_edges)
    used_negatives = set()
    neg_gen = torch.Generator().manual_seed(seed + 1)

    train_neg = sample_negatives(
        data.num_nodes, len(train_pos), true_edges, used_negatives, neg_gen
    )
    val_neg = sample_negatives(
        data.num_nodes, len(val_pos), true_edges, used_negatives, neg_gen
    )
    test_neg = sample_negatives(
        data.num_nodes, len(test_pos), true_edges, used_negatives, neg_gen
    )

    # Important: only training positives are used for message passing.
    train_edge_index = make_bidirectional_edge_index(train_pos)

    train_label_index, train_label = make_labels(train_pos, train_neg)
    val_label_index, val_label = make_labels(val_pos, val_neg)
    test_label_index, test_label = make_labels(test_pos, test_neg)

    train_data = Data(
        x=data.x,
        num_nodes=data.num_nodes,
        edge_index=train_edge_index,
        edge_label_index=train_label_index,
        edge_label=train_label,
    )
    val_data = Data(
        x=data.x,
        num_nodes=data.num_nodes,
        edge_index=train_edge_index,
        edge_label_index=val_label_index,
        edge_label=val_label,
    )
    test_data = Data(
        x=data.x,
        num_nodes=data.num_nodes,
        edge_index=train_edge_index,
        edge_label_index=test_label_index,
        edge_label=test_label,
    )

    # Simple leakage checks.
    assert set(train_pos).isdisjoint(set(val_pos))
    assert set(train_pos).isdisjoint(set(test_pos))
    assert set(val_pos).isdisjoint(set(test_pos))
    assert set(train_neg).isdisjoint(true_edges)
    assert set(val_neg).isdisjoint(true_edges)
    assert set(test_neg).isdisjoint(true_edges)

    meta = {
        "dataset": "Citeseer",
        "num_nodes": data.num_nodes,
        "num_total_positive_edges": n_total,
        "num_train_positive": len(train_pos),
        "num_val_positive": len(val_pos),
        "num_test_positive": len(test_pos),
        "num_train_negative": len(train_neg),
        "num_val_negative": len(val_neg),
        "num_test_negative": len(test_neg),
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": 1.0 - train_ratio - val_ratio,
        "seed": seed,
    }

    return {
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "metadata": meta,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="data/Planetoid")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default="data/citeseer_link_pred_split.pt")
    args = parser.parse_args()

    split = prepare_split(
        root=args.root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    m = split["metadata"]
    print("Citeseer link prediction split")
    print(
        f"Positives (train/val/test): {m['num_train_positive']} / "
        f"{m['num_val_positive']} / {m['num_test_positive']}"
    )
    print(
        f"Negatives (train/val/test): {m['num_train_negative']} / "
        f"{m['num_val_negative']} / {m['num_test_negative']}"
    )

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(split, save_path)
    print(f"Saved to {save_path}")


if __name__ == "__main__":
    main()
