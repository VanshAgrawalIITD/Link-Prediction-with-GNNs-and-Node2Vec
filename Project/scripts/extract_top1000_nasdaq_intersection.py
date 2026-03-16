#!/usr/bin/env python3
"""Build top-1000 NASDAQ-by-market-cap list and intersect with local NASDAQ tickers."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

NASDAQ_SCREENER_URL = (
    "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=12000&offset=0&download=true"
)


def progress(step: int, total: int, msg: str) -> None:
    print(f"[{step}/{total}] {msg}")


def normalize(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def parse_market_cap(value: object) -> float:
    s = str(value).strip().replace(",", "")
    if s in ("", "None", "nan", "NaN"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def fetch_nasdaq_screener_rows() -> list[dict]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json, text/plain, */*",
        "Referer": "https://www.nasdaq.com/",
    }
    resp = requests.get(NASDAQ_SCREENER_URL, headers=headers, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    rows = payload.get("data", {}).get("rows", [])
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("Nasdaq screener API returned no rows.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Get top 1000 NASDAQ symbols by market cap from web and intersect with nasdaq_tickers.csv"
    )
    parser.add_argument(
        "--nasdaq-file",
        type=Path,
        default=Path("data/tickers/nasdaq_tickers.csv"),
        help="Path to nasdaq_tickers.csv",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=1000,
        help="Number of top NASDAQ symbols to keep (default: 1000)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tickers"),
        help="Output directory",
    )
    args = parser.parse_args()

    total = 8
    t0 = time.perf_counter()

    progress(1, total, f"Loading NASDAQ tickers from: {args.nasdaq_file}")
    nasdaq_df = pd.read_csv(args.nasdaq_file)
    if "ticker" not in nasdaq_df.columns:
        raise ValueError("NASDAQ file must contain 'ticker' column.")
    nasdaq_set = set(normalize(nasdaq_df["ticker"]).tolist())
    print(f"    -> NASDAQ symbols in local file: {len(nasdaq_set)}")

    progress(2, total, "Fetching market-cap ranked stock universe from web")
    rows = fetch_nasdaq_screener_rows()
    print(f"    -> Rows fetched: {len(rows)}")

    progress(3, total, "Converting API payload to dataframe")
    all_df = pd.DataFrame(rows)
    if "symbol" not in all_df.columns:
        raise ValueError("API payload missing 'symbol' column.")
    if "marketCap" not in all_df.columns:
        raise ValueError("API payload missing 'marketCap' column.")

    all_df["symbol"] = normalize(all_df["symbol"])
    all_df["marketCapNum"] = all_df["marketCap"].apply(parse_market_cap)
    all_df["name"] = all_df.get("name", "")
    all_df = all_df[all_df["symbol"] != ""].copy()

    progress(4, total, "Intersecting web universe with local NASDAQ symbol list")
    inter_df = all_df[all_df["symbol"].isin(nasdaq_set)].copy()
    print(f"    -> Intersection candidates: {len(inter_df)}")

    progress(5, total, "Sorting by market cap (desc)")
    inter_df = inter_df.sort_values(["marketCapNum", "symbol"], ascending=[False, True]).reset_index(drop=True)

    progress(6, total, f"Selecting top {args.top_n} NASDAQ symbols")
    top_df = inter_df.head(args.top_n).copy()
    print(f"    -> Selected rows: {len(top_df)}")

    if len(top_df) < args.top_n:
        raise RuntimeError(
            f"Only {len(top_df)} symbols available in intersection; requested {args.top_n}."
        )

    progress(7, total, f"Writing outputs to: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    top_detail_path = args.output_dir / f"nasdaq_top{args.top_n}_by_marketcap_intersection.csv"
    top_tickers_path = args.output_dir / f"nasdaq_top{args.top_n}_tickers.csv"

    top_df[["symbol", "name", "marketCapNum"]].rename(
        columns={"symbol": "ticker", "marketCapNum": "market_cap"}
    ).to_csv(top_detail_path, index=False)
    top_df[["symbol"]].rename(columns={"symbol": "ticker"}).to_csv(top_tickers_path, index=False)

    progress(8, total, "Completed")
    elapsed = time.perf_counter() - t0
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Saved: {top_detail_path.resolve()}")
    print(f"Saved: {top_tickers_path.resolve()}")


if __name__ == "__main__":
    main()

