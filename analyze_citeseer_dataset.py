#!/usr/bin/env python3
"""Analyze and visualize Citeseer (Planetoid) dataset properties."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.decomposition import PCA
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


def summarize_degrees(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    src = edge_index[0].cpu().numpy()
    deg = np.bincount(src, minlength=num_nodes)
    return deg


def main() -> None:
    root = "data/Planetoid"
    name = "Citeseer"

    enable_torch_load_compat()
    dataset = Planetoid(root=root, name=name)
    data = dataset[0]

    edge_index, _ = remove_self_loops(data.edge_index)
    undirected_edge_index = to_undirected(edge_index, num_nodes=data.num_nodes)

    num_nodes = int(data.num_nodes)
    num_features = int(data.num_node_features)
    num_classes = int(dataset.num_classes)
    num_edges_directed = int(edge_index.size(1))
    num_edges_undirected = int(undirected_edge_index.size(1) // 2)

    density = (2.0 * num_edges_undirected) / (num_nodes * (num_nodes - 1))

    x = data.x.cpu().numpy()
    y = data.y.cpu().numpy()

    class_counts = np.bincount(y, minlength=num_classes)
    degrees = summarize_degrees(undirected_edge_index, num_nodes)

    feature_nonzero = int(np.count_nonzero(x))
    feature_total = int(x.size)
    feature_sparsity = 1.0 - (feature_nonzero / feature_total)

    print("Citeseer dataset summary")
    print(f"Nodes: {num_nodes}")
    print(f"Undirected edges: {num_edges_undirected}")
    print(f"Directed edges (stored): {num_edges_directed}")
    print(f"Node features: {num_features}")
    print(f"Classes: {num_classes}")
    print(f"Graph density: {density:.6f}")
    print()

    print("Feature matrix")
    print(f"Shape: {x.shape}")
    print(f"Non-zero entries: {feature_nonzero}")
    print(f"Sparsity: {feature_sparsity:.4f}")
    print()

    print("Degree statistics")
    print(f"Min: {degrees.min()}")
    print(f"Max: {degrees.max()}")
    print(f"Mean: {degrees.mean():.2f}")
    print(f"Median: {np.median(degrees):.2f}")
    print(f"Std: {degrees.std(ddof=0):.2f}")
    print(f"90th percentile: {np.percentile(degrees, 90):.2f}")
    print(f"99th percentile: {np.percentile(degrees, 99):.2f}")
    print()

    print("Class counts")
    for i, c in enumerate(class_counts.tolist()):
        print(f"Class {i}: {c}")

    out_dir = Path("analysis_outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Degree histogram
    plt.figure(figsize=(7, 4.5))
    plt.hist(degrees, bins=40, color="#2b7a78", edgecolor="white")
    plt.title("Citeseer Degree Distribution")
    plt.xlabel("Degree")
    plt.ylabel("Number of nodes")
    plt.tight_layout()
    degree_path = out_dir / "citeseer_degree_hist.png"
    plt.savefig(degree_path, dpi=180)
    plt.close()

    # Class distribution
    plt.figure(figsize=(7, 4.5))
    plt.bar(np.arange(num_classes), class_counts, color="#3a506b")
    plt.title("Citeseer Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of nodes")
    plt.tight_layout()
    class_path = out_dir / "citeseer_class_counts.png"
    plt.savefig(class_path, dpi=180)
    plt.close()

    # PCA projection of features
    pca = PCA(n_components=2, random_state=42)
    x_2d = pca.fit_transform(x)

    plt.figure(figsize=(7, 5.5))
    sc = plt.scatter(x_2d[:, 0], x_2d[:, 1], c=y, cmap="tab10", s=8, alpha=0.8)
    plt.title("Citeseer Node Features (PCA 2D)")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(sc, label="Class")
    plt.tight_layout()
    pca_path = out_dir / "citeseer_pca_features.png"
    plt.savefig(pca_path, dpi=180)
    plt.close()

    print()
    print("Saved plots:")
    print(degree_path)
    print(class_path)
    print(pca_path)


if __name__ == "__main__":
    main()
