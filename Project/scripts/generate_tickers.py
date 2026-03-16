#!/usr/bin/env python3
"""Generate ticker lists for NASDAQ, NYSE, and NSE from official exchange files."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/nasdaqlisted.txt"
OTHER_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/symdir/otherlisted.txt"
NSE_EQUITY_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
NSE_EQUITY_FALLBACK_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


def _progress(step: int, total: int, message: str) -> None:
    print(f"[{step}/{total}] {message}")


def _read_csv_with_progress(name: str, url: str, sep: str = ",") -> pd.DataFrame:
    print(f"    -> Fetching {name}: {url}")
    start = time.perf_counter()
    df = pd.read_csv(url, sep=sep)
    elapsed = time.perf_counter() - start
    print(f"    -> Loaded {name}: rows={len(df)}, cols={len(df.columns)}, {elapsed:.2f}s")
    return df


def _read_nse_csv_with_retry(series_name: str = "NSE equity list") -> pd.DataFrame:
    urls = [NSE_EQUITY_URL, NSE_EQUITY_FALLBACK_URL]
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        )
    }

    for url in urls:
        print(f"    -> Fetching {series_name}: {url}")
        start = time.perf_counter()
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                elapsed = time.perf_counter() - start
                print(
                    f"    -> Loaded {series_name}: rows={len(df)}, cols={len(df.columns)}, "
                    f"{elapsed:.2f}s (attempt {attempt})"
                )
                return df
            except Exception as exc:  # noqa: BLE001
                print(f"    -> Attempt {attempt} failed ({exc})")
                time.sleep(1.5 * attempt)

    raise RuntimeError("Failed to fetch NSE equity list from both primary and fallback URLs.")


def _drop_trailer(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    if col_name in df.columns:
        return df[df[col_name].astype(str).str.strip() != "File Creation Time"].copy()
    return df.copy()


def _first_existing_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _clean_symbols(series: pd.Series) -> list[str]:
    symbols = (
        series.dropna()
        .astype(str)
        .str.strip()
        .str.upper()
    )
    symbols = symbols[(symbols != "") & (~symbols.str.contains(r"\$", regex=True))]
    return sorted(symbols.unique().tolist())


def generate_nasdaq_tickers() -> list[str]:
    nasdaq_df = _read_csv_with_progress("NASDAQ listed file", NASDAQ_LISTED_URL, sep="|")
    nasdaq_df = _drop_trailer(nasdaq_df, "Symbol")
    symbol_col = _first_existing_column(nasdaq_df, ["Symbol", "NASDAQ Symbol"])
    if symbol_col is None:
        raise ValueError("NASDAQ listed file missing expected symbol column.")
    tickers = _clean_symbols(nasdaq_df[symbol_col])
    print(f"    -> NASDAQ cleaned tickers: {len(tickers)}")
    return tickers


def generate_nyse_tickers() -> list[str]:
    other_df = _read_csv_with_progress("Other listed file", OTHER_LISTED_URL, sep="|")
    other_df = _drop_trailer(other_df, "ACT Symbol")
    other_df = _drop_trailer(other_df, "CQS Symbol")

    exchange_col = _first_existing_column(
        other_df, ["Exchange", "Listing Exchange", "Market Category"]
    )
    if exchange_col is None:
        raise ValueError(
            f"Could not find exchange column in otherlisted file. Columns: {list(other_df.columns)}"
        )

    # NASDAQ Trader convention: N = NYSE in the "Exchange" column.
    nyse_df = other_df[other_df[exchange_col].astype(str).str.upper() == "N"].copy()

    symbol_col = _first_existing_column(nyse_df, ["ACT Symbol", "CQS Symbol", "NASDAQ Symbol"])
    if symbol_col is None:
        raise ValueError("NYSE filtered file missing expected symbol column.")

    tickers = _clean_symbols(nyse_df[symbol_col])
    print(f"    -> NYSE cleaned tickers: {len(tickers)}")
    return tickers


def generate_nse_tickers(series_filter: str = "EQ") -> list[str]:
    nse_df = _read_nse_csv_with_retry("NSE equity list")
    if "SYMBOL" not in nse_df.columns:
        raise ValueError(f"NSE equity list missing SYMBOL column. Columns: {list(nse_df.columns)}")

    if "SERIES" in nse_df.columns and series_filter:
        nse_df = nse_df[nse_df["SERIES"].astype(str).str.upper() == series_filter.upper()].copy()
        print(f"    -> NSE rows after SERIES={series_filter.upper()} filter: {len(nse_df)}")

    tickers = _clean_symbols(nse_df["SYMBOL"])
    print(f"    -> NSE cleaned tickers: {len(tickers)}")
    return tickers


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate official exchange ticker lists.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory where CSV files are saved.",
    )
    parser.add_argument(
        "--nse-series",
        type=str,
        default="EQ",
        help="NSE series filter (default: EQ). Pass empty string to disable filter.",
    )
    args = parser.parse_args()

    total_steps = 7
    _progress(1, total_steps, "Preparing output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    _progress(2, total_steps, "Generating NASDAQ ticker list")
    nasdaq_tickers = generate_nasdaq_tickers()
    _progress(3, total_steps, "Generating NYSE ticker list")
    nyse_tickers = generate_nyse_tickers()
    _progress(4, total_steps, "Generating NSE ticker list")
    nse_tickers = generate_nse_tickers(series_filter=args.nse_series)
    _progress(5, total_steps, "Building NSE Yahoo-format tickers")
    nse_yahoo_tickers = [f"{ticker}.NS" for ticker in nse_tickers]

    _progress(6, total_steps, "Writing CSV outputs")
    pd.DataFrame({"ticker": nasdaq_tickers}).to_csv(args.output_dir / "nasdaq_tickers.csv", index=False)
    pd.DataFrame({"ticker": nyse_tickers}).to_csv(args.output_dir / "nyse_tickers.csv", index=False)
    pd.DataFrame({"ticker": nse_tickers}).to_csv(args.output_dir / "nse_tickers_raw.csv", index=False)
    pd.DataFrame({"ticker": nse_yahoo_tickers}).to_csv(
        args.output_dir / "nse_tickers_yahoo.csv", index=False
    )

    _progress(7, total_steps, "Completed")
    print(f"NASDAQ tickers: {len(nasdaq_tickers)}")
    print(f"NYSE tickers:   {len(nyse_tickers)}")
    print(f"NSE tickers:    {len(nse_tickers)}")
    print(f"Saved CSV files to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
