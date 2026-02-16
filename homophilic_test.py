#!/usr/bin/env python3
"""Simple homophily check on Citeseer."""

import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import remove_self_loops, to_undirected


def enable_torch_load_compat() -> None:
    """Keep torch_geometric dataset loading working on PyTorch 2.6+."""
    original_torch_load = torch.load

    def torch_load_compat(*args, **kwargs):
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = torch_load_compat


def main() -> None:
    enable_torch_load_compat()

    dataset = Planetoid(root="data/Planetoid", name="Citeseer")
    data = dataset[0]

    edge_index, _ = remove_self_loops(data.edge_index)
    edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)

    src, dst = edge_index
    edge_homophily = (data.y[src] == data.y[dst]).float().mean().item()

    class_counts = torch.bincount(data.y, minlength=dataset.num_classes).float()
    class_probs = class_counts / class_counts.sum()
    random_baseline = torch.sum(class_probs * class_probs).item()

    print(f"h_edge: {edge_homophily:.4f}")
    print(f"h_rand: {random_baseline:.4f}")


if __name__ == "__main__":
    main()
