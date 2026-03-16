#!/usr/bin/env python3
"""Run the v3 RT-GCN follow-up sweep and preserve both significance baselines."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


ANALYSIS_FILES = [
    "enhanced_newey_west_by_slice.csv",
    "enhanced_newey_west_stouffer.csv",
    "enhanced_block_bootstrap_pooled.csv",
    "enhanced_block_bootstrap_slice_mean.csv",
    "ENHANCED_HYPOTHESIS.md",
]


def move_analysis_artifacts(results_dir: Path, prefix: str) -> None:
    for name in ANALYSIS_FILES:
        src = results_dir / name
        if not src.exists():
            continue
        if name == "ENHANCED_HYPOTHESIS.md":
            dst = results_dir / f"{prefix}.md"
        else:
            dst = results_dir / f"{prefix}_{name}"
        shutil.move(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full-v3 RT-GCN follow-up variants.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("../Financial-Forecasting-with-GNNs/data/processed/us_parity"),
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--seeds", type=str, default="2023,2024,2025,2026,2027,2028,2029,2030,2031,2032,2033,2034")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-symbols", type=int, default=64)
    parser.add_argument("--bootstrap-iters", type=int, default=5000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = root / "results" / f"us_plan_ladder_significance_v3_rtgcn_next_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        str(root / "scripts" / "train_us_plan_ladder_rtgcn_variants.py"),
        "--data-dir",
        str(args.data_dir),
        "--out-dir",
        str(out_dir),
        "--device",
        args.device,
        "--seeds",
        args.seeds,
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--max-symbols",
        str(args.max_symbols),
        "--num-pairs",
        "256",
        "--paradigms",
        "rtgcn_static,rtgcn_mixhop_gated,rtgcn_teleport_adaptive,rtgcn_gated,rtgcn_relational",
        "--relation-base-variants",
        "industry,wiki,dtw",
    ]
    analyze_vs_rtgcn = [
        sys.executable,
        str(root / "scripts" / "analyze_hypothesis_enhanced.py"),
        "--results-dir",
        str(out_dir),
        "--baseline",
        "rtgcn_static",
        "--models",
        "rtgcn_mixhop_gated,rtgcn_teleport_adaptive,rtgcn_gated,rtgcn_relational",
        "--bootstrap-iters",
        str(args.bootstrap_iters),
    ]

    subprocess.run(train_cmd, check=True, cwd=root)
    subprocess.run(analyze_vs_rtgcn, check=True, cwd=root)
    move_analysis_artifacts(out_dir, prefix="enhanced_vs_rtgcn_static")
    print("Completed v3 RT-GCN follow-up run:", out_dir)


if __name__ == "__main__":
    main()
