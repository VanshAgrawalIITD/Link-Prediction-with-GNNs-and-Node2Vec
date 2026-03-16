#!/usr/bin/env python3
"""Enhanced hypothesis testing for strategy comparisons.

Adds higher-power tests over daily paired return differentials:
1) Newey-West (HAC) test per (market, seed), then Stouffer combine p-values.
2) Block bootstrap on pooled daily returns for IRR/Sharpe deltas vs baseline.
3) Block bootstrap on slice-level IRR/Sharpe deltas vs baseline.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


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


def newey_west_se(x: np.ndarray, lags: int) -> float:
    n = len(x)
    if n <= 1:
        return 1.0
    xc = x - x.mean()
    gamma0 = float(np.dot(xc, xc) / n)
    var = gamma0
    max_lag = min(lags, n - 1)
    for lag in range(1, max_lag + 1):
        w = 1.0 - lag / (max_lag + 1)
        gamma = float(np.dot(xc[lag:], xc[:-lag]) / n)
        var += 2.0 * w * gamma
    var = max(var, 1e-18)
    return float(np.sqrt(var / n))


def block_bootstrap_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    out: list[int] = []
    while len(out) < n:
        start = int(rng.integers(0, n))
        out.extend((start + j) % n for j in range(block_len))
    return np.array(out[:n], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run enhanced hypothesis tests on backtest outputs.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=str, default="no_graph_temporal")
    parser.add_argument("--models", type=str, default="static_graph_sage,edge_predictor_topk_memory,learned_sparse_topk_memory,learned_sparse_topk_memory_factors")
    parser.add_argument("--bootstrap-iters", type=int, default=5000)
    parser.add_argument("--block-len", type=int, default=10)
    parser.add_argument("--nw-lags", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    daily = pd.read_csv(args.results_dir / "daily_metrics.csv")

    slices: dict[str, list[tuple[str, int, np.ndarray, np.ndarray]]] = defaultdict(list)
    for (market, seed), g in daily.groupby(["market", "seed"]):
        b = g[g["paradigm"] == args.baseline][["date", "portfolio_return_1d"]].rename(columns={"portfolio_return_1d": "base"})
        for model in models:
            x = g[g["paradigm"] == model][["date", "portfolio_return_1d"]].rename(columns={"portfolio_return_1d": "model"})
            j = b.merge(x, on="date", how="inner").dropna().sort_values("date")
            if j.empty:
                continue
            slices[model].append((market, int(seed), j["base"].to_numpy(dtype=float), j["model"].to_numpy(dtype=float)))

    rng = np.random.default_rng(args.seed)

    # 1) Newey-West per-slice + Stouffer combine.
    nw_rows: list[dict[str, Any]] = []
    stouffer_rows: list[dict[str, Any]] = []
    for model, arr in slices.items():
        zs = []
        ws = []
        for market, seed, base_r, model_r in arr:
            diff = model_r - base_r
            mu = float(np.mean(diff))
            se = newey_west_se(diff, lags=args.nw_lags)
            z = mu / se if se > 0 else 0.0
            p = float(1.0 - norm.cdf(z))  # one-sided H1: model > baseline
            nw_rows.append(
                {
                    "model": model,
                    "market": market,
                    "seed": seed,
                    "n_days": int(len(diff)),
                    "mean_daily_diff": mu,
                    "newey_west_se": se,
                    "z_stat": z,
                    "p_value_one_sided": p,
                }
            )
            zs.append(z)
            ws.append(math.sqrt(max(1, len(diff))))
        z_arr = np.array(zs, dtype=float)
        w_arr = np.array(ws, dtype=float)
        z_comb = float(np.sum(w_arr * z_arr) / np.sqrt(np.sum(w_arr**2)))
        p_comb = float(1.0 - norm.cdf(z_comb))
        stouffer_rows.append(
            {
                "model": model,
                "n_slices": int(len(z_arr)),
                "combined_z": z_comb,
                "combined_p_value_one_sided": p_comb,
            }
        )

    nw_df = pd.DataFrame(nw_rows)
    st_df = pd.DataFrame(stouffer_rows).sort_values("combined_p_value_one_sided")
    nw_df.to_csv(args.results_dir / "enhanced_newey_west_by_slice.csv", index=False)
    st_df.to_csv(args.results_dir / "enhanced_newey_west_stouffer.csv", index=False)

    # 2) Block bootstrap on pooled daily returns.
    pooled_rows: list[dict[str, Any]] = []
    # 3) Block bootstrap on slice-level metric deltas (mean over slices).
    slice_rows: list[dict[str, Any]] = []

    for model, arr in slices.items():
        base_all = np.concatenate([b for _, _, b, _ in arr])
        model_all = np.concatenate([m for _, _, _, m in arr])
        obs_irr_pool = annualized_irr(model_all) - annualized_irr(base_all)
        obs_sr_pool = sharpe_ratio(model_all) - sharpe_ratio(base_all)

        obs_irr_slice = float(np.mean([annualized_irr(m) - annualized_irr(b) for _, _, b, m in arr]))
        obs_sr_slice = float(np.mean([sharpe_ratio(m) - sharpe_ratio(b) for _, _, b, m in arr]))

        boot_irr_pool = np.empty(args.bootstrap_iters, dtype=float)
        boot_sr_pool = np.empty(args.bootstrap_iters, dtype=float)
        boot_irr_slice = np.empty(args.bootstrap_iters, dtype=float)
        boot_sr_slice = np.empty(args.bootstrap_iters, dtype=float)

        for i in range(args.bootstrap_iters):
            base_pool_parts = []
            model_pool_parts = []
            irr_diffs = []
            sr_diffs = []
            for _, _, base_r, model_r in arr:
                idx = block_bootstrap_indices(len(base_r), args.block_len, rng)
                bb = base_r[idx]
                mm = model_r[idx]
                base_pool_parts.append(bb)
                model_pool_parts.append(mm)
                irr_diffs.append(annualized_irr(mm) - annualized_irr(bb))
                sr_diffs.append(sharpe_ratio(mm) - sharpe_ratio(bb))

            base_pool = np.concatenate(base_pool_parts)
            model_pool = np.concatenate(model_pool_parts)
            boot_irr_pool[i] = annualized_irr(model_pool) - annualized_irr(base_pool)
            boot_sr_pool[i] = sharpe_ratio(model_pool) - sharpe_ratio(base_pool)
            boot_irr_slice[i] = float(np.mean(irr_diffs))
            boot_sr_slice[i] = float(np.mean(sr_diffs))

        p_irr_pool = float((np.sum(boot_irr_pool <= 0.0) + 1) / (args.bootstrap_iters + 1))
        p_sr_pool = float((np.sum(boot_sr_pool <= 0.0) + 1) / (args.bootstrap_iters + 1))
        p_irr_slice = float((np.sum(boot_irr_slice <= 0.0) + 1) / (args.bootstrap_iters + 1))
        p_sr_slice = float((np.sum(boot_sr_slice <= 0.0) + 1) / (args.bootstrap_iters + 1))

        pooled_rows.append(
            {
                "model": model,
                "obs_irr_diff_pooled": obs_irr_pool,
                "p_irr_one_sided": p_irr_pool,
                "irr_ci95_low": float(np.quantile(boot_irr_pool, 0.025)),
                "irr_ci95_high": float(np.quantile(boot_irr_pool, 0.975)),
                "obs_sharpe_diff_pooled": obs_sr_pool,
                "p_sharpe_one_sided": p_sr_pool,
                "sharpe_ci95_low": float(np.quantile(boot_sr_pool, 0.025)),
                "sharpe_ci95_high": float(np.quantile(boot_sr_pool, 0.975)),
            }
        )
        slice_rows.append(
            {
                "model": model,
                "obs_irr_diff_slice_mean": obs_irr_slice,
                "p_irr_one_sided": p_irr_slice,
                "irr_ci95_low": float(np.quantile(boot_irr_slice, 0.025)),
                "irr_ci95_high": float(np.quantile(boot_irr_slice, 0.975)),
                "obs_sharpe_diff_slice_mean": obs_sr_slice,
                "p_sharpe_one_sided": p_sr_slice,
                "sharpe_ci95_low": float(np.quantile(boot_sr_slice, 0.025)),
                "sharpe_ci95_high": float(np.quantile(boot_sr_slice, 0.975)),
            }
        )

    pooled_df = pd.DataFrame(pooled_rows).sort_values("p_irr_one_sided")
    slice_df = pd.DataFrame(slice_rows).sort_values("p_irr_one_sided")
    pooled_df.to_csv(args.results_dir / "enhanced_block_bootstrap_pooled.csv", index=False)
    slice_df.to_csv(args.results_dir / "enhanced_block_bootstrap_slice_mean.csv", index=False)

    lines: list[str] = []
    lines.append("# Enhanced Hypothesis Testing")
    lines.append("")
    lines.append(f"Baseline: `{args.baseline}`")
    lines.append(f"Models: `{', '.join(models)}`")
    lines.append(f"Block bootstrap: {args.bootstrap_iters} iterations, block_len={args.block_len}")
    lines.append(f"Newey-West lags: {args.nw_lags}")
    lines.append("")
    lines.append("## Newey-West + Stouffer (mean daily return differential)")
    for _, r in st_df.iterrows():
        lines.append(
            f"- {r['model']}: combined_z={r['combined_z']:.4f}, "
            f"p(one-sided)={r['combined_p_value_one_sided']:.5f}"
        )
    lines.append("")
    lines.append("## Block Bootstrap (pooled daily returns)")
    for _, r in pooled_df.iterrows():
        lines.append(
            f"- {r['model']}: IRR diff={r['obs_irr_diff_pooled']:.4f}, p={r['p_irr_one_sided']:.5f}; "
            f"Sharpe diff={r['obs_sharpe_diff_pooled']:.4f}, p={r['p_sharpe_one_sided']:.5f}"
        )
    lines.append("")
    lines.append("## Block Bootstrap (slice-mean metric deltas)")
    for _, r in slice_df.iterrows():
        lines.append(
            f"- {r['model']}: IRR diff={r['obs_irr_diff_slice_mean']:.4f}, p={r['p_irr_one_sided']:.5f}; "
            f"Sharpe diff={r['obs_sharpe_diff_slice_mean']:.4f}, p={r['p_sharpe_one_sided']:.5f}"
        )

    (args.results_dir / "ENHANCED_HYPOTHESIS.md").write_text("\n".join(lines))
    print("Saved enhanced hypothesis artifacts in", args.results_dir)


if __name__ == "__main__":
    main()
