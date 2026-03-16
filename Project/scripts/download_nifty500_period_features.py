#!/usr/bin/env python3
"""Download Yahoo Finance daily features for a symbol universe over an arbitrary period."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from collect_nifty500_current_features import (
    compute_features,
    fetch_csv_from_urls,
    fetch_yahoo_adj_close,
    nse_equity_symbols,
    pick_sample_rows,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Yahoo-derived daily features for a symbol universe.")
    parser.add_argument(
        "--source-features-csv",
        type=Path,
        default=Path(
            "outputs/nifty500_2019_constituents_features_corrected/"
            "nifty500_2019_constituents_nse_daily_features_2019_to_latest.csv"
        ),
    )
    parser.add_argument(
        "--universe",
        type=str,
        default="csv_symbols",
        choices=["csv_symbols", "nse_listed_by_date"],
        help="Universe source. 'csv_symbols' uses the symbol column in --source-features-csv. "
        "'nse_listed_by_date' uses the current NSE equity master filtered by DATE OF LISTING <= period-start.",
    )
    parser.add_argument("--period-start", type=str, required=True, help="Inclusive period start date (YYYY-MM-DD).")
    parser.add_argument("--period-end", type=str, required=True, help="Inclusive period end date (YYYY-MM-DD).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for the downloaded feature CSV and summary artifacts.",
    )
    parser.add_argument(
        "--warmup-days",
        type=int,
        default=60,
        help="Extra calendar days to download before period-start so rolling MAs are valid on the first period dates.",
    )
    parser.add_argument("--sleep-seconds", type=float, default=0.05)
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    period_start = datetime.fromisoformat(args.period_start).date()
    period_end = datetime.fromisoformat(args.period_end).date()
    if period_start >= period_end:
        raise ValueError(f"period-start must be before period-end, got {period_start} and {period_end}")

    if args.universe == "csv_symbols":
        symbols_df = pd.read_csv(args.source_features_csv, usecols=["symbol"])
        symbols = sorted(symbols_df["symbol"].astype(str).str.strip().str.upper().unique().tolist())
        universe_summary = {
            "universe_type": "csv_symbols",
            "source_symbol_universe": str(args.source_features_csv.resolve()),
        }
    else:
        eq_url = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
        eq_df, source_url = fetch_csv_from_urls([eq_url], "SYMBOL")
        eq_df.columns = [c.strip().upper() for c in eq_df.columns]
        if "SERIES" in eq_df.columns:
            eq_df = eq_df[eq_df["SERIES"].astype(str).str.strip().str.upper() == "EQ"].copy()
        eq_df["SYMBOL"] = eq_df["SYMBOL"].astype(str).str.strip().str.upper()
        eq_df["DATE OF LISTING"] = pd.to_datetime(eq_df["DATE OF LISTING"], format="%d-%b-%Y", errors="coerce")
        eligible = eq_df[eq_df["DATE OF LISTING"].notna() & (eq_df["DATE OF LISTING"].dt.date <= period_start)].copy()
        symbols = sorted(eligible["SYMBOL"].unique().tolist())
        universe_summary = {
            "universe_type": "nse_listed_by_date_current_master_filtered",
            "nse_master_source_url": source_url,
            "eligible_symbol_count": int(len(symbols)),
            "max_listing_date_in_universe": str(eligible["DATE OF LISTING"].max().date()) if not eligible.empty else None,
        }

    download_start = (period_start - timedelta(days=args.warmup_days)).isoformat()
    download_end_exclusive = (period_end + timedelta(days=1)).isoformat()

    def fetch_one(symbol: str) -> tuple[str, pd.DataFrame]:
        price_df = fetch_yahoo_adj_close(symbol, start=download_start, end_exclusive=download_end_exclusive)
        time.sleep(args.sleep_seconds)
        return symbol, compute_features(price_df, symbol) if not price_df.empty else pd.DataFrame()

    frames: list[pd.DataFrame] = []
    failures: list[dict[str, str]] = []
    total = len(symbols)
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        future_map = {pool.submit(fetch_one, symbol): symbol for symbol in symbols}
        for idx, future in enumerate(as_completed(future_map), start=1):
            symbol = future_map[future]
            print(f"    -> {idx}/{total} {symbol}")
            try:
                symbol_result, feature_df = future.result()
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    {
                        "symbol": symbol,
                        "status": "fail",
                        "detail": f"exception:{type(exc).__name__}",
                        "source_url": f"https://finance.yahoo.com/quote/{symbol}.NS/history/",
                    }
                )
                continue
            if feature_df.empty:
                failures.append(
                    {
                        "symbol": symbol_result,
                        "status": "fail",
                        "detail": "missing_or_empty_adj_close_history",
                        "source_url": f"https://finance.yahoo.com/quote/{symbol_result}.NS/history/",
                    }
                )
                continue
            frames.append(feature_df)

    features = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    features = features.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_dir / "nifty500_2019_constituents_nse_daily_features_period.csv"
    features.to_csv(dataset_path, index=False)
    pd.DataFrame(failures).to_csv(args.output_dir / "download_failures.csv", index=False)
    sample_symbols = sorted(features["symbol"].unique())[:3] if not features.empty else []
    pick_sample_rows(features, sample_symbols).to_csv(args.output_dir / "sample_rows_3_symbols.csv", index=False)

    summary = {
        "output_dataset": str(dataset_path.resolve()),
        "period_start": args.period_start,
        "period_end": args.period_end,
        "download_start": download_start,
        "download_end_exclusive": download_end_exclusive,
        "warmup_days": args.warmup_days,
        "symbol_count_requested": len(symbols),
        "symbol_count_downloaded": int(features["symbol"].nunique()) if not features.empty else 0,
        "row_count": int(len(features)),
        "failed_symbols": int(len(failures)),
    }
    summary.update(universe_summary)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
