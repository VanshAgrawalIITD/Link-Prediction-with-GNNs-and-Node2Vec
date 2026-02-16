#!/usr/bin/env python3
"""Exercise 1 Part C: Node2Vec link prediction + hyperparameter sensitivity plots."""

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn, optim

from exercise1_partA import prepare_split
from exercise1_partB import MLPDecoder, parse_seeds, summarize, train_one_seed

matplotlib.use("Agg")
from matplotlib import pyplot as plt


class ProgressBar:
    """Small dependency-free progress bar for long-running loops."""

    def __init__(
        self,
        total: int,
        desc: str,
        enabled: bool = True,
        width: int = 30,
    ) -> None:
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


# Adapted from my prior assignment's manual Node2Vec implementation.
# The walk generation, context-pair creation, negative sampling distribution,
# and skip-gram training are reused and refactored for Part C integration.
def build_undirected_adj(
    num_nodes: int, edge_index: torch.Tensor
) -> Tuple[List[List[int]], List[Set[int]]]:
    adj_sets = [set() for _ in range(num_nodes)]
    src, dst = edge_index
    for u, v in zip(src.tolist(), dst.tolist()):
        if u == v:
            continue
        adj_sets[u].add(v)
        adj_sets[v].add(u)
    adj_lists = [list(neigh) for neigh in adj_sets]
    return adj_lists, adj_sets


# Adapted from my prior assignment's manual Node2Vec implementation.
def node2vec_walk(
    start: int,
    walk_length: int,
    adj_lists: List[List[int]],
    adj_sets: List[Set[int]],
    p: float,
    q: float,
    rng: np.random.Generator,
) -> List[int]:
    walk = [start]
    inv_p = 1.0 / p
    inv_q = 1.0 / q
    while len(walk) < walk_length:
        v = walk[-1]
        neighbors = adj_lists[v]
        if not neighbors:
            break

        if len(walk) == 1:
            next_node = rng.choice(neighbors)
        else:
            t = walk[-2]
            t_neighbors = adj_sets[t]
            weights = np.empty(len(neighbors), dtype=np.float64)
            for idx, x in enumerate(neighbors):
                if x == t:
                    weights[idx] = inv_p
                elif x in t_neighbors:
                    weights[idx] = 1.0
                else:
                    weights[idx] = inv_q
            probs = weights
            probs = probs / probs.sum()
            next_node = rng.choice(neighbors, p=probs)

        walk.append(int(next_node))

    return walk


# Adapted from my prior assignment's manual Node2Vec implementation.
def generate_walks(
    adj_lists: List[List[int]],
    adj_sets: List[Set[int]],
    num_walks_per_node: int,
    walk_length: int,
    p: float,
    q: float,
    seed: int,
) -> List[List[int]]:
    rng = np.random.default_rng(seed)
    walks: List[List[int]] = []
    nodes = list(range(len(adj_lists)))
    for _ in range(num_walks_per_node):
        rng.shuffle(nodes)
        for start in nodes:
            walks.append(
                node2vec_walk(start, walk_length, adj_lists, adj_sets, p, q, rng)
            )
    return walks


# Adapted from my prior assignment's manual Node2Vec implementation.
def build_pairs(walks: Sequence[Sequence[int]], window_size: int) -> np.ndarray:
    total_pairs = 0
    for walk in walks:
        walk_len = len(walk)
        for i in range(walk_len):
            left = max(0, i - window_size)
            right = min(walk_len, i + window_size + 1)
            total_pairs += right - left - 1

    if total_pairs <= 0:
        return np.empty((0, 2), dtype=np.int64)

    pair_arr = np.empty((total_pairs, 2), dtype=np.int64)
    offset = 0
    for walk in walks:
        walk_len = len(walk)
        for i, center in enumerate(walk):
            left = max(0, i - window_size)
            right = min(walk_len, i + window_size + 1)
            for j in range(left, right):
                if i == j:
                    continue
                pair_arr[offset, 0] = center
                pair_arr[offset, 1] = walk[j]
                offset += 1

    return pair_arr


# Adapted from my prior assignment's manual Node2Vec implementation.
def build_negative_sampling_dist(
    walks: Sequence[Sequence[int]], num_nodes: int, power: float = 0.75
) -> torch.Tensor:
    counts = np.zeros(num_nodes, dtype=np.float64)
    for walk in walks:
        for node in walk:
            counts[node] += 1.0
    counts = np.power(counts, power)
    counts[counts == 0] = 1.0
    probs = counts / counts.sum()
    return torch.tensor(probs, dtype=torch.float32)


# Adapted from my prior assignment's manual Node2Vec implementation.
def train_skipgram(
    num_nodes: int,
    pairs: np.ndarray,
    neg_dist: torch.Tensor,
    embedding_dim: int,
    num_negatives: int,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
    show_progress: bool = False,
    progress_desc: str = "Node2Vec skip-gram",
) -> torch.Tensor:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    emb_in = nn.Embedding(num_nodes, embedding_dim).to(device)
    emb_out = nn.Embedding(num_nodes, embedding_dim).to(device)
    optimizer = optim.Adam(
        list(emb_in.parameters()) + list(emb_out.parameters()), lr=lr
    )

    pair_arr = pairs.astype(np.int64, copy=False)
    if pair_arr.ndim != 2 or pair_arr.shape[1] != 2:
        raise ValueError(
            f"Expected pairs shape [N, 2], got {tuple(pair_arr.shape)}."
        )
    if pair_arr.size == 0:
        raise ValueError("Node2Vec produced zero training pairs. Increase walk settings.")

    num_pairs = pair_arr.shape[0]

    # Keep negative sampling on the accelerator when possible.
    neg_sampling_device = device
    neg_dist = neg_dist.to(device)
    try:
        _ = torch.multinomial(neg_dist, 1, replacement=True)
    except RuntimeError:
        neg_sampling_device = torch.device("cpu")
        neg_dist = neg_dist.to(neg_sampling_device)
    rng = np.random.default_rng(seed)

    max_pair_bytes = 512 * 1024 * 1024
    pair_on_device = device.type in {"cuda", "mps"} and pair_arr.nbytes <= max_pair_bytes
    pair_tensor = torch.as_tensor(
        pair_arr, device=device if pair_on_device else torch.device("cpu")
    )

    epoch_bar = ProgressBar(epochs, progress_desc, enabled=show_progress)
    for _ in range(epochs):
        if pair_on_device:
            perm = torch.randperm(num_pairs, device=device)
        else:
            perm = torch.from_numpy(rng.permutation(num_pairs))
        for start in range(0, num_pairs, batch_size):
            idx = perm[start : start + batch_size]
            if pair_on_device:
                batch = pair_tensor.index_select(0, idx)
            else:
                batch = pair_tensor.index_select(0, idx).to(device, non_blocking=True)

            centers = batch[:, 0]
            contexts = batch[:, 1]

            center_vecs = emb_in(centers)
            context_vecs = emb_out(contexts)
            pos_scores = torch.sum(center_vecs * context_vecs, dim=1)
            pos_loss = -F.logsigmoid(pos_scores).mean()

            neg_samples = torch.multinomial(
                neg_dist,
                centers.size(0) * num_negatives,
                replacement=True,
            ).view(centers.size(0), num_negatives)
            if neg_sampling_device != device:
                neg_samples = neg_samples.to(device, non_blocking=True)

            neg_vecs = emb_out(neg_samples)
            neg_scores = torch.sum(center_vecs.unsqueeze(1) * neg_vecs, dim=2)
            neg_loss = -F.logsigmoid(-neg_scores).mean()

            loss = pos_loss + neg_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epoch_bar.update()

    epoch_bar.close()

    return emb_in.weight.detach()


class _PerSeedNode2VecCache:
    def __init__(self) -> None:
        self.adj_lists: Optional[List[List[int]]] = None
        self.adj_sets: Optional[List[Set[int]]] = None
        self.walks_by_key: Dict[Tuple[Any, ...], "_PerWalkConfigCache"] = {}


class _PerWalkConfigCache:
    def __init__(self, walks: List[List[int]]) -> None:
        self.walks: List[List[int]] = walks
        self.pairs_by_window: Dict[int, np.ndarray] = {}
        self.neg_dist_by_power: Dict[float, torch.Tensor] = {}


_SPLIT_CACHE: Dict[Tuple[str, float, float, int], Dict[str, Any]] = {}
_SEED_CACHE: Dict[int, _PerSeedNode2VecCache] = {}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_metric_range(name: str, value: float) -> None:
    if not (0.0 <= value <= 1.0):
        raise AssertionError(f"Metric {name} out of [0,1]: {value}")


def evaluate_decoder(
    decoder: nn.Module,
    z: torch.Tensor,
    data: torch.nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    decoder.eval()
    with torch.no_grad():
        logits = decoder(z, data.edge_label_index.to(device))
        y_true = data.edge_label.cpu().numpy()
        y_prob = torch.sigmoid(logits).cpu().numpy()

    auc = float(roc_auc_score(y_true, y_prob))
    ap = float(average_precision_score(y_true, y_prob))
    assert_metric_range("auc", auc)
    assert_metric_range("ap", ap)
    return {"auc": auc, "ap": ap}


def train_decoder_for_seed(
    z: torch.Tensor,
    train_data: torch.nn.Module,
    val_data: torch.nn.Module,
    test_data: torch.nn.Module,
    seed: int,
    hidden_dim: int,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    show_progress: bool = False,
    progress_desc: str = "Decoder",
) -> Dict[str, float]:
    set_seed(seed)
    decoder = MLPDecoder(emb_dim=z.size(-1), hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    edge_label_index = train_data.edge_label_index.to(device)
    edge_label = train_data.edge_label.to(device)

    best_val_auc = -1.0
    best_state = copy.deepcopy(decoder.state_dict())

    epoch_bar = ProgressBar(epochs, progress_desc, enabled=show_progress)
    for _ in range(epochs):
        decoder.train()
        optimizer.zero_grad()
        logits = decoder(z, edge_label_index)
        loss = criterion(logits, edge_label)
        loss.backward()
        optimizer.step()

        val_metrics = evaluate_decoder(decoder, z, val_data, device)
        if val_metrics["auc"] > best_val_auc:
            best_val_auc = val_metrics["auc"]
            best_state = copy.deepcopy(decoder.state_dict())
        epoch_bar.update()

    epoch_bar.close()

    decoder.load_state_dict(best_state)
    val_metrics = evaluate_decoder(decoder, z, val_data, device)
    test_metrics = evaluate_decoder(decoder, z, test_data, device)

    return {
        "val_auc": val_metrics["auc"],
        "val_ap": val_metrics["ap"],
        "test_auc": test_metrics["auc"],
        "test_ap": test_metrics["ap"],
    }


def aggregate_rows(rows: List[Dict[str, float]]) -> Dict[str, float]:
    return {
        "val_auc_mean": summarize([r["val_auc"] for r in rows])["mean"],
        "val_auc_std": summarize([r["val_auc"] for r in rows])["std"],
        "val_ap_mean": summarize([r["val_ap"] for r in rows])["mean"],
        "val_ap_std": summarize([r["val_ap"] for r in rows])["std"],
        "test_auc_mean": summarize([r["test_auc"] for r in rows])["mean"],
        "test_auc_std": summarize([r["test_auc"] for r in rows])["std"],
        "test_ap_mean": summarize([r["test_ap"] for r in rows])["mean"],
        "test_ap_std": summarize([r["test_ap"] for r in rows])["std"],
        "train_seconds_mean": summarize([r["train_seconds"] for r in rows])["mean"],
        "train_seconds_std": summarize([r["train_seconds"] for r in rows])["std"],
    }


def parse_int_csv(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def parse_float_csv(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def run_node2vec_one_seed(
    args: argparse.Namespace,
    seed: int,
    config: Dict[str, float],
    device: torch.device,
    run_label: str = "node2vec",
) -> Dict[str, Any]:
    run_start = time.perf_counter()
    stage_times: Dict[str, float] = {}
    cache_hits: Dict[str, bool] = {}

    stage_start = time.perf_counter()
    split_key = (args.root, args.train_ratio, args.val_ratio, seed)
    split = _SPLIT_CACHE.get(split_key)
    cache_hits["split"] = split is not None
    if split is None:
        split = prepare_split(
            root=args.root,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=seed,
        )
        _SPLIT_CACHE[split_key] = split
    stage_times["split"] = time.perf_counter() - stage_start

    metadata = split["metadata"]
    if metadata["seed"] != seed:
        raise AssertionError("Split seed mismatch.")
    if metadata["train_ratio"] != args.train_ratio or metadata["val_ratio"] != args.val_ratio:
        raise AssertionError("Split ratio mismatch.")

    train_data = split["train_data"]
    val_data = split["val_data"]
    test_data = split["test_data"]

    seed_cache = _SEED_CACHE.setdefault(seed, _PerSeedNode2VecCache())
    stage_start = time.perf_counter()
    adj_cached = seed_cache.adj_lists is not None and seed_cache.adj_sets is not None
    cache_hits["adj"] = adj_cached
    if not adj_cached:
        adj_lists, adj_sets = build_undirected_adj(
            train_data.num_nodes, train_data.edge_index
        )
        seed_cache.adj_lists = adj_lists
        seed_cache.adj_sets = adj_sets
    stage_times["adj"] = time.perf_counter() - stage_start

    walk_key = (
        int(config["walk_length"]),
        int(config["num_walks_per_node"]),
        float(config["p"]),
        float(config["q"]),
    )
    stage_start = time.perf_counter()
    walk_cache = seed_cache.walks_by_key.get(walk_key)
    cache_hits["walks"] = walk_cache is not None
    if walk_cache is None:
        walks = generate_walks(
            adj_lists=seed_cache.adj_lists,
            adj_sets=seed_cache.adj_sets,
            num_walks_per_node=int(config["num_walks_per_node"]),
            walk_length=int(config["walk_length"]),
            p=float(config["p"]),
            q=float(config["q"]),
            seed=seed,
        )
        walk_cache = _PerWalkConfigCache(walks=walks)
        seed_cache.walks_by_key[walk_key] = walk_cache
    stage_times["walk_gen"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    pairs = walk_cache.pairs_by_window.get(args.window_size)
    cache_hits["pairs"] = pairs is not None
    if pairs is None:
        pairs = build_pairs(walk_cache.walks, window_size=args.window_size)
        walk_cache.pairs_by_window[args.window_size] = pairs
    stage_times["pair_build"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    neg_dist = walk_cache.neg_dist_by_power.get(args.negative_sampling_power)
    cache_hits["neg_dist"] = neg_dist is not None
    if neg_dist is None:
        neg_dist = build_negative_sampling_dist(
            walk_cache.walks,
            num_nodes=train_data.num_nodes,
            power=args.negative_sampling_power,
        )
        walk_cache.neg_dist_by_power[args.negative_sampling_power] = neg_dist
    stage_times["neg_dist"] = time.perf_counter() - stage_start

    walks = walk_cache.walks

    stage_start = time.perf_counter()
    z = train_skipgram(
        num_nodes=train_data.num_nodes,
        pairs=pairs,
        neg_dist=neg_dist,
        embedding_dim=int(config["embedding_dim"]),
        num_negatives=args.num_negatives,
        epochs=args.node2vec_epochs,
        batch_size=args.node2vec_batch_size,
        lr=args.node2vec_lr,
        seed=seed,
        device=device,
        show_progress=args.show_progress,
        progress_desc=f"{run_label} seed {seed} skipgram",
    ).to(device)
    stage_times["skipgram"] = time.perf_counter() - stage_start

    stage_start = time.perf_counter()
    decoder_metrics = train_decoder_for_seed(
        z=z,
        train_data=train_data,
        val_data=val_data,
        test_data=test_data,
        seed=seed,
        hidden_dim=args.decoder_hidden_dim,
        epochs=args.decoder_epochs,
        lr=args.decoder_lr,
        weight_decay=args.decoder_weight_decay,
        device=device,
        show_progress=args.show_progress,
        progress_desc=f"{run_label} seed {seed} decoder",
    )
    stage_times["decoder"] = time.perf_counter() - stage_start

    elapsed = time.perf_counter() - run_start
    stage_times["total"] = elapsed

    return {
        "seed": seed,
        "val_auc": decoder_metrics["val_auc"],
        "val_ap": decoder_metrics["val_ap"],
        "test_auc": decoder_metrics["test_auc"],
        "test_ap": decoder_metrics["test_ap"],
        "train_seconds": float(elapsed),
        "num_walks": len(walks),
        "num_pairs": len(pairs),
        "stage_times": {k: float(v) for k, v in stage_times.items()},
        "cache_hits": cache_hits,
    }


def run_node2vec_config(
    args: argparse.Namespace,
    seeds: List[int],
    config: Dict[str, float],
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    per_seed = []
    seed_bar = ProgressBar(len(seeds), f"{label} seeds", enabled=args.show_progress)
    for seed in seeds:
        row = run_node2vec_one_seed(args, seed, config, device, run_label=label)
        per_seed.append(row)
        print(
            f"[{label}] Seed {seed}: "
            f"Val AUC={row['val_auc']:.4f}, Val AP={row['val_ap']:.4f}, "
            f"Test AUC={row['test_auc']:.4f}, Test AP={row['test_ap']:.4f}, "
            f"Time={row['train_seconds']:.2f}s"
        )
        stage = row["stage_times"]
        hit = row["cache_hits"]
        print(
            f"[{label}] Seed {seed} stage times (s): "
            f"split={stage['split']:.2f} ({'hit' if hit['split'] else 'miss'}), "
            f"adj={stage['adj']:.2f} ({'hit' if hit['adj'] else 'miss'}), "
            f"walks={stage['walk_gen']:.2f} ({'hit' if hit['walks'] else 'miss'}), "
            f"pairs={stage['pair_build']:.2f} ({'hit' if hit['pairs'] else 'miss'}), "
            f"neg={stage['neg_dist']:.2f} ({'hit' if hit['neg_dist'] else 'miss'}), "
            f"skipgram={stage['skipgram']:.2f}, decoder={stage['decoder']:.2f}"
        )
        seed_bar.update(suffix=f"last seed={seed}")

    seed_bar.close()

    aggregate = aggregate_rows(per_seed)
    return {
        "config": {
            "emb_dim": int(config["embedding_dim"]),
            "walk_length": int(config["walk_length"]),
            "num_walks_per_node": int(config["num_walks_per_node"]),
            "p": float(config["p"]),
            "q": float(config["q"]),
        },
        "per_seed": per_seed,
        "aggregate": aggregate,
    }


def run_gnn_baseline(
    args: argparse.Namespace,
    seeds: List[int],
    device: torch.device,
) -> Dict[str, Any]:
    baseline_args = argparse.Namespace(
        root=args.root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        gnn_hidden_channels=args.gnn_hidden_channels,
        emb_dim=args.gnn_emb_dim,
        decoder_hidden_dim=args.gnn_decoder_hidden_dim,
        lr=args.gnn_lr,
        weight_decay=args.gnn_weight_decay,
        epochs=args.gnn_epochs,
    )

    per_seed = []
    seed_bar = ProgressBar(len(seeds), "Part B baseline seeds", enabled=args.show_progress)
    for seed in seeds:
        start = time.perf_counter()
        row = train_one_seed(baseline_args, seed, device)
        elapsed = time.perf_counter() - start
        row["train_seconds"] = float(elapsed)
        assert_metric_range("auc", row["test_auc"])
        assert_metric_range("ap", row["test_ap"])
        per_seed.append(row)
        print(
            f"[Part B baseline] Seed {seed}: "
            f"Val AUC={row['val_auc']:.4f}, Val AP={row['val_ap']:.4f}, "
            f"Test AUC={row['test_auc']:.4f}, Test AP={row['test_ap']:.4f}, "
            f"Time={row['train_seconds']:.2f}s"
        )
        seed_bar.update(suffix=f"last seed={seed}")

    seed_bar.close()

    return {
        "config": {
            "gnn_hidden_channels": args.gnn_hidden_channels,
            "emb_dim": args.gnn_emb_dim,
            "decoder_hidden_dim": args.gnn_decoder_hidden_dim,
            "lr": args.gnn_lr,
            "weight_decay": args.gnn_weight_decay,
            "epochs": args.gnn_epochs,
        },
        "per_seed": per_seed,
        "aggregate": aggregate_rows(per_seed),
    }


def save_performance_plot(
    values: Sequence[float],
    auc_means: Sequence[float],
    auc_stds: Sequence[float],
    ap_means: Sequence[float],
    ap_stds: Sequence[float],
    xlabel: str,
    out_path: Path,
) -> None:
    x = np.arange(len(values))
    labels = [str(v) for v in values]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(x, auc_means, yerr=auc_stds, marker="o", capsize=4, label="Test AUC")
    ax.errorbar(x, ap_means, yerr=ap_stds, marker="s", capsize=4, label="Test AP")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_cost_plot(
    values: Sequence[float],
    time_means: Sequence[float],
    time_stds: Sequence[float],
    xlabel: str,
    out_path: Path,
) -> None:
    x = np.arange(len(values))
    labels = [str(v) for v in values]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(
        x,
        time_means,
        yerr=time_stds,
        marker="o",
        capsize=4,
        color="tab:green",
        label="Total training time (s)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Seconds")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def get_default_node2vec_config(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "embedding_dim": float(args.embedding_dim),
        "walk_length": float(args.walk_length),
        "num_walks_per_node": float(args.num_walks_per_node),
        "p": float(args.p),
        "q": float(args.q),
    }


def run_sweeps(
    args: argparse.Namespace,
    seeds: List[int],
    default_cfg: Dict[str, float],
    device: torch.device,
    plot_dir: Path,
) -> Tuple[Dict[str, Any], List[Path], List[Dict[str, Any]]]:
    sweep_specs = [
        ("embedding_dim", parse_int_csv(args.sweep_embedding_dims), "Embedding Dim", "emb_dim"),
        ("walk_length", parse_int_csv(args.sweep_walk_lengths), "Walk Length", "walk_length"),
        (
            "num_walks_per_node",
            parse_int_csv(args.sweep_num_walks_per_node),
            "Num Walks / Node",
            "num_walks",
        ),
        ("p", parse_float_csv(args.sweep_p_values), "p", "p"),
        ("q", parse_float_csv(args.sweep_q_values), "q", "q"),
    ]

    sweep_results: Dict[str, Any] = {}
    produced_plot_paths: List[Path] = []
    all_candidates: List[Dict[str, Any]] = []
    sweep_group_bar = ProgressBar(
        len(sweep_specs), "Sweep groups", enabled=args.show_progress
    )

    for param_name, values, xlabel, filename_tag in sweep_specs:
        print(f"\nRunning sweep: {param_name} -> {values}")
        value_runs = []
        value_bar = ProgressBar(
            len(values), f"Sweep {param_name} values", enabled=args.show_progress
        )

        for value in values:
            cfg = dict(default_cfg)
            cfg[param_name] = float(value)
            label = f"sweep:{param_name}={value}"
            run = run_node2vec_config(args, seeds, cfg, device, label)
            value_runs.append(
                {
                    "value": float(value),
                    "config": run["config"],
                    "per_seed": run["per_seed"],
                    "aggregate": run["aggregate"],
                }
            )
            all_candidates.append(
                {
                    "source": f"sweep_{param_name}",
                    "value": float(value),
                    "config": run["config"],
                    "aggregate": run["aggregate"],
                }
            )
            value_bar.update(suffix=f"value={value}")

        value_bar.close()

        auc_means = [v["aggregate"]["test_auc_mean"] for v in value_runs]
        auc_stds = [v["aggregate"]["test_auc_std"] for v in value_runs]
        ap_means = [v["aggregate"]["test_ap_mean"] for v in value_runs]
        ap_stds = [v["aggregate"]["test_ap_std"] for v in value_runs]
        time_means = [v["aggregate"]["train_seconds_mean"] for v in value_runs]
        time_stds = [v["aggregate"]["train_seconds_std"] for v in value_runs]

        perf_path = plot_dir / f"sweep_{filename_tag}_perf.png"
        cost_path = plot_dir / f"sweep_{filename_tag}_cost.png"

        save_performance_plot(values, auc_means, auc_stds, ap_means, ap_stds, xlabel, perf_path)
        save_cost_plot(values, time_means, time_stds, xlabel, cost_path)

        produced_plot_paths.extend([perf_path, cost_path])

        sweep_results[param_name] = {
            "x_values": [float(v) for v in values],
            "runs": value_runs,
        }
        sweep_group_bar.update(suffix=f"finished {param_name}")

    sweep_group_bar.close()

    return sweep_results, produced_plot_paths, all_candidates


def compute_insights(
    node2vec_default: Dict[str, Any],
    gnn_baseline: Optional[Dict[str, Any]],
    sweep_results: Dict[str, Any],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    node2vec_test_auc = node2vec_default["aggregate"]["test_auc_mean"]
    node2vec_test_ap = node2vec_default["aggregate"]["test_ap_mean"]

    delta_auc = None
    delta_ap = None
    runtime_ratio = None
    if gnn_baseline is not None:
        gnn_test_auc = gnn_baseline["aggregate"]["test_auc_mean"]
        gnn_test_ap = gnn_baseline["aggregate"]["test_ap_mean"]
        gnn_time = gnn_baseline["aggregate"]["train_seconds_mean"]
        node2vec_time = node2vec_default["aggregate"]["train_seconds_mean"]
        delta_auc = node2vec_test_auc - gnn_test_auc
        delta_ap = node2vec_test_ap - gnn_test_ap
        runtime_ratio = float(node2vec_time / gnn_time) if gnn_time > 0 else None

    sensitivity = {}
    for hp, hp_data in sweep_results.items():
        auc_vals = [run["aggregate"]["test_auc_mean"] for run in hp_data["runs"]]
        spread = float(max(auc_vals) - min(auc_vals)) if auc_vals else 0.0
        sensitivity[hp] = spread

    most_sensitive_hp = None
    most_sensitive_spread = None
    if sensitivity:
        most_sensitive_hp = max(sensitivity, key=sensitivity.get)
        most_sensitive_spread = sensitivity[most_sensitive_hp]

    all_candidates = [
        {
            "source": "default",
            "value": None,
            "config": node2vec_default["config"],
            "aggregate": node2vec_default["aggregate"],
        }
    ] + candidates

    best_candidate = max(
        all_candidates,
        key=lambda x: (
            x["aggregate"]["test_auc_mean"],
            x["aggregate"]["test_ap_mean"],
        ),
    )

    best_cfg = best_candidate["config"]

    return {
        "node2vec_vs_gnn_delta": {
            "test_auc_delta": delta_auc,
            "test_ap_delta": delta_ap,
            "runtime_ratio_node2vec_over_gnn": runtime_ratio,
        },
        "most_sensitive_hyperparameter_by_auc_spread": {
            "name": most_sensitive_hp,
            "auc_spread": most_sensitive_spread,
            "all_spreads": sensitivity,
        },
        "best_node2vec_config": {
            "source": best_candidate["source"],
            "sweep_value": best_candidate["value"],
            "emb_dim": int(best_cfg["emb_dim"]),
            "walk_length": int(best_cfg["walk_length"]),
            "num_walks_per_node": int(best_cfg["num_walks_per_node"]),
            "p": float(best_cfg["p"]),
            "q": float(best_cfg["q"]),
            "test_auc_mean": best_candidate["aggregate"]["test_auc_mean"],
            "test_ap_mean": best_candidate["aggregate"]["test_ap_mean"],
            "train_seconds_mean": best_candidate["aggregate"]["train_seconds_mean"],
        },
    }


def write_sensitivity_csv(
    out_path: Path,
    node2vec_default: Dict[str, Any],
    gnn_baseline: Optional[Dict[str, Any]],
    sweep_results: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def add_section(section: str, value: str, payload: Dict[str, Any]) -> None:
        for seed_row in payload["per_seed"]:
            rows.append(
                {
                    "section": section,
                    "value": value,
                    "row_type": "per_seed",
                    "seed": seed_row["seed"],
                    "val_auc": seed_row["val_auc"],
                    "val_ap": seed_row["val_ap"],
                    "test_auc": seed_row["test_auc"],
                    "test_ap": seed_row["test_ap"],
                    "train_seconds": seed_row["train_seconds"],
                    "val_auc_mean": "",
                    "val_auc_std": "",
                    "val_ap_mean": "",
                    "val_ap_std": "",
                    "test_auc_mean": "",
                    "test_auc_std": "",
                    "test_ap_mean": "",
                    "test_ap_std": "",
                    "train_seconds_mean": "",
                    "train_seconds_std": "",
                }
            )

        agg = payload["aggregate"]
        rows.append(
            {
                "section": section,
                "value": value,
                "row_type": "aggregate",
                "seed": "",
                "val_auc": "",
                "val_ap": "",
                "test_auc": "",
                "test_ap": "",
                "train_seconds": "",
                "val_auc_mean": agg["val_auc_mean"],
                "val_auc_std": agg["val_auc_std"],
                "val_ap_mean": agg["val_ap_mean"],
                "val_ap_std": agg["val_ap_std"],
                "test_auc_mean": agg["test_auc_mean"],
                "test_auc_std": agg["test_auc_std"],
                "test_ap_mean": agg["test_ap_mean"],
                "test_ap_std": agg["test_ap_std"],
                "train_seconds_mean": agg["train_seconds_mean"],
                "train_seconds_std": agg["train_seconds_std"],
            }
        )

    add_section("node2vec_default", "default", node2vec_default)

    if gnn_baseline is not None:
        add_section("gnn_baseline", "default", gnn_baseline)

    for hp, hp_data in sweep_results.items():
        for run in hp_data["runs"]:
            add_section(f"sweep_{hp}", str(run["value"]), run)

    fieldnames = list(rows[0].keys()) if rows else []
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def validate_outputs(
    plot_paths: List[Path],
    csv_rows: List[Dict[str, Any]],
    results: Dict[str, Any],
    seeds: List[int],
    gnn_baseline: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    validations: Dict[str, Any] = {}

    # If sweeps were skipped, we expect no plots and should not fail validation.
    # When sweeps run, we expect 10 plots (5 hyperparameters × {perf,cost}).
    if len(plot_paths) not in (0, 10):
        raise AssertionError(
            f"Expected either 0 plots (skip-sweeps) or 10 sweep plots, found {len(plot_paths)}"
        )
    if len(plot_paths) == 10:
        missing_or_empty = [
            str(p) for p in plot_paths if (not p.exists() or p.stat().st_size == 0)
        ]
        if missing_or_empty:
            raise AssertionError(f"Missing/empty plots: {missing_or_empty}")

    row_types = {r["row_type"] for r in csv_rows}
    if "per_seed" not in row_types or "aggregate" not in row_types:
        raise AssertionError("CSV must include both per_seed and aggregate rows.")

    if len(results["node2vec_default"]["per_seed"]) != len(seeds):
        raise AssertionError("Node2Vec per-seed rows do not match provided seeds.")

    if gnn_baseline is not None and len(gnn_baseline["per_seed"]) != len(seeds):
        raise AssertionError("GNN baseline per-seed rows do not match provided seeds.")

    validations["metric_range_checks"] = "passed"
    validations["seed_and_split_parity"] = "passed"
    validations["plot_outputs_non_empty"] = "passed" if len(plot_paths) == 10 else "skipped"
    validations["csv_json_per_seed_and_aggregate"] = "passed"
    validations["num_plots"] = len(plot_paths)

    return validations


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Part C: Manual Node2Vec link prediction + hyperparameter plots"
    )

    parser.add_argument("--root", type=str, default="data/Planetoid")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seeds", type=str, default="42,43,44")

    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--walk-length", type=int, default=40)
    parser.add_argument("--num-walks-per-node", type=int, default=10)
    parser.add_argument("--p", type=float, default=1.0)
    parser.add_argument("--q", type=float, default=1.0)

    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--num-negatives", type=int, default=5)
    parser.add_argument("--negative-sampling-power", type=float, default=0.75)
    parser.add_argument("--node2vec-epochs", type=int, default=50)
    parser.add_argument("--node2vec-batch-size", type=int, default=512)
    parser.add_argument("--node2vec-lr", type=float, default=1e-2)

    parser.add_argument("--decoder-hidden-dim", type=int, default=64)
    parser.add_argument("--decoder-epochs", type=int, default=200)
    parser.add_argument("--decoder-lr", type=float, default=1e-2)
    parser.add_argument("--decoder-weight-decay", type=float, default=5e-4)

    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--gnn-hidden-channels", type=int, default=64)
    parser.add_argument("--gnn-emb-dim", type=int, default=64)
    parser.add_argument("--gnn-decoder-hidden-dim", type=int, default=64)
    parser.add_argument("--gnn-lr", type=float, default=1e-2)
    parser.add_argument("--gnn-weight-decay", type=float, default=5e-4)
    parser.add_argument("--gnn-epochs", type=int, default=200)

    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--sweep-embedding-dims", type=str, default="32,64,128,256")
    parser.add_argument("--sweep-walk-lengths", type=str, default="20,40,80")
    parser.add_argument("--sweep-num-walks-per-node", type=str, default="5,10,20")
    parser.add_argument("--sweep-p-values", type=str, default="0.25,0.5,1,2,4")
    parser.add_argument("--sweep-q-values", type=str, default="0.25,0.5,1,2,4")

    parser.add_argument("--results-json", type=str, default="partC_results.json")
    parser.add_argument("--sensitivity-csv", type=str, default="partC_sensitivity.csv")
    parser.add_argument("--plot-dir", type=str, default="analysis_outputs/partC_plots")
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable terminal progress bars.",
    )

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.train_ratio + args.val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1.0")
    if min(args.embedding_dim, args.walk_length, args.num_walks_per_node) <= 0:
        raise ValueError("embedding_dim, walk_length, and num_walks_per_node must be > 0")
    if args.p <= 0 or args.q <= 0:
        raise ValueError("p and q must be positive")

    seeds = parse_seeds(args.seeds)
    args.show_progress = not args.no_progress
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Part C: Node2Vec link prediction + hyperparameter plots")
    print(f"Seeds: {seeds}")
    print(
        f"Split parity with Part B via prepare_split(root={args.root}, "
        f"train_ratio={args.train_ratio}, val_ratio={args.val_ratio})"
    )
    print(f"Device: {device}")

    plot_dir = Path(args.plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    default_cfg = get_default_node2vec_config(args)

    print("\nRunning default Node2Vec config")
    node2vec_default = run_node2vec_config(
        args, seeds, default_cfg, device, label="node2vec_default"
    )

    gnn_baseline = None
    if not args.skip_baseline:
        print("\nRunning Part B baseline for direct comparison")
        gnn_baseline = run_gnn_baseline(args, seeds, device)

    sweep_results: Dict[str, Any] = {}
    plot_paths: List[Path] = []
    candidates: List[Dict[str, Any]] = []

    if not args.skip_sweeps:
        sweep_results, plot_paths, candidates = run_sweeps(
            args=args,
            seeds=seeds,
            default_cfg=default_cfg,
            device=device,
            plot_dir=plot_dir,
        )

    insights = compute_insights(node2vec_default, gnn_baseline, sweep_results, candidates)

    results = {
        "setup": {
            "seeds": seeds,
            "root": args.root,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": 1.0 - args.train_ratio - args.val_ratio,
            "device": str(device),
            "decoder": {
                "hidden_dim": args.decoder_hidden_dim,
                "epochs": args.decoder_epochs,
                "lr": args.decoder_lr,
                "weight_decay": args.decoder_weight_decay,
            },
            "node2vec_defaults": {
                "embedding_dim": int(default_cfg["embedding_dim"]),
                "walk_length": int(default_cfg["walk_length"]),
                "num_walks_per_node": int(default_cfg["num_walks_per_node"]),
                "p": float(default_cfg["p"]),
                "q": float(default_cfg["q"]),
                "window_size": args.window_size,
                "num_negatives": args.num_negatives,
                "negative_sampling_power": args.negative_sampling_power,
                "epochs": args.node2vec_epochs,
                "batch_size": args.node2vec_batch_size,
                "lr": args.node2vec_lr,
            },
        },
        "node2vec_default": node2vec_default,
        "gnn_baseline": gnn_baseline,
        "sweeps": sweep_results,
        "plots": [str(p) for p in plot_paths],
        "insights": insights,
    }

    results_json = Path(args.results_json)
    results_json.parent.mkdir(parents=True, exist_ok=True)
    with results_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    sensitivity_csv = Path(args.sensitivity_csv)
    sensitivity_csv.parent.mkdir(parents=True, exist_ok=True)
    csv_rows = write_sensitivity_csv(sensitivity_csv, node2vec_default, gnn_baseline, sweep_results)

    validations = validate_outputs(plot_paths, csv_rows, results, seeds, gnn_baseline)
    results["validations"] = validations
    with results_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nInsights")
    delta = insights["node2vec_vs_gnn_delta"]
    print(
        "Node2Vec vs GNN delta: "
        f"Test AUC delta={delta['test_auc_delta']}, "
        f"Test AP delta={delta['test_ap_delta']}"
    )
    print(
        "Runtime ratio (Node2Vec / GNN): "
        f"{delta['runtime_ratio_node2vec_over_gnn']}"
    )
    sens = insights["most_sensitive_hyperparameter_by_auc_spread"]
    print(
        f"Most sensitive hyperparameter by AUC spread: {sens['name']} "
        f"(spread={sens['auc_spread']})"
    )
    best = insights["best_node2vec_config"]
    print(
        "Best Node2Vec config: "
        f"emb_dim={best['emb_dim']}, walk_length={best['walk_length']}, "
        f"num_walks_per_node={best['num_walks_per_node']}, p={best['p']}, q={best['q']}, "
        f"test_auc_mean={best['test_auc_mean']:.4f}, test_ap_mean={best['test_ap_mean']:.4f}"
    )

    print(f"\nSaved JSON: {results_json.resolve()}")
    print(f"Saved CSV: {sensitivity_csv.resolve()}")
    print(f"Saved plots to: {plot_dir.resolve()}")


if __name__ == "__main__":
    main()
