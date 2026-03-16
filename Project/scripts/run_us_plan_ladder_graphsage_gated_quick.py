#!/usr/bin/env python3
"""Run a fast gated-GraphSAGE vs no-graph comparison plus hypothesis test."""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick gated GraphSAGE experiment runner.")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--seeds", type=str, default="2023,2024")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-symbols", type=int, default=48)
    parser.add_argument("--bootstrap-iters", type=int, default=1000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = args.out_dir
    if out_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = root / "results" / f"us_plan_ladder_graphsage_gated_quick_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_cmd = [
        sys.executable,
        str(root / "scripts" / "train_us_plan_ladder_graphsage_gated.py"),
        "--out-dir",
        str(out_dir),
        "--device",
        args.device,
        "--seeds",
        args.seeds,
        "--epochs",
        str(args.epochs),
        "--max-symbols",
        str(args.max_symbols),
    ]
    analyze_cmd = [
        sys.executable,
        str(root / "scripts" / "analyze_hypothesis_enhanced.py"),
        "--results-dir",
        str(out_dir),
        "--baseline",
        "no_graph_temporal",
        "--models",
        "static_graph_sage,static_graph_sage_gated,static_graph_sage_mixhop,static_graph_sage_teleport",
        "--bootstrap-iters",
        str(args.bootstrap_iters),
    ]

    subprocess.run(train_cmd, check=True, cwd=root)
    subprocess.run(analyze_cmd, check=True, cwd=root)
    print("Completed quick gated GraphSAGE run:", out_dir)


if __name__ == "__main__":
    main()
