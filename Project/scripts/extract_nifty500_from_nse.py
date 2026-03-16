#!/usr/bin/env python3
"""Fetch Nifty 500 constituents from web and intersect with NSE ticker universe."""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

import pandas as pd
import requests

NIFTY500_URLS = [
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
]


def progress(step: int, total: int, msg: str) -> None:
    print(f"[{step}/{total}] {msg}")


def normalize(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def fetch_nifty500_csv() -> tuple[pd.DataFrame, str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        )
    }
    for url in NIFTY500_URLS:
        for attempt in range(1, 4):
            try:
                resp = requests.get(url, headers=headers, timeout=30)
                resp.raise_for_status()
                df = pd.read_csv(io.StringIO(resp.text))
                if "Symbol" not in df.columns:
                    raise ValueError(f"'Symbol' column not found in {url}")
                return df, url
            except Exception as exc:  # noqa: BLE001
                print(f"    -> Fetch failed ({url}, attempt {attempt}): {exc}")
                time.sleep(1.5 * attempt)
    raise RuntimeError("Unable to fetch Nifty 500 CSV from all known URLs.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Get Nifty 500 list from web and intersect with local NSE ticker file."
    )
    parser.add_argument(
        "--nse-file",
        type=Path,
        default=Path("data/tickers/nse_tickers_raw.csv"),
        help="Path to nse_tickers_raw.csv",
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

    progress(1, total, f"Loading NSE ticker file: {args.nse_file}")
    nse_df = pd.read_csv(args.nse_file)
    if "ticker" not in nse_df.columns:
        raise ValueError("NSE ticker file must contain column: ticker")
    nse_set = set(normalize(nse_df["ticker"]).tolist())
    print(f"    -> NSE ticker count: {len(nse_set)}")

    progress(2, total, "Fetching Nifty 500 constituents from web")
    nifty500_df, source_url = fetch_nifty500_csv()
    print(f"    -> Source URL: {source_url}")
    print(f"    -> Raw rows fetched: {len(nifty500_df)}")

    progress(3, total, "Normalizing symbols")
    nifty_symbols = sorted(set(normalize(nifty500_df["Symbol"]).tolist()))
    print(f"    -> Unique Nifty 500 symbols: {len(nifty_symbols)}")

    progress(4, total, "Intersecting with NSE tickers")
    matched = sorted([s for s in nifty_symbols if s in nse_set])
    missing = sorted([s for s in nifty_symbols if s not in nse_set])
    print(f"    -> Matched symbols: {len(matched)}")
    print(f"    -> Missing symbols: {len(missing)}")

    progress(5, total, "Preparing output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    progress(6, total, "Writing full Nifty 500 symbol list")
    pd.DataFrame({"ticker": nifty_symbols}).to_csv(
        args.output_dir / "nifty500_web.csv",
        index=False,
    )

    progress(7, total, "Writing intersection and missing files")
    pd.DataFrame({"ticker": matched}).to_csv(
        args.output_dir / "nifty500_from_nse_tickers.csv",
        index=False,
    )
    pd.DataFrame({"ticker": missing}).to_csv(
        args.output_dir / "nifty500_missing_from_nse_tickers.csv",
        index=False,
    )

    progress(8, total, "Completed")
    elapsed = time.perf_counter() - t0
    print(f"Elapsed: {elapsed:.2f}s")
    print(f"Saved: {(args.output_dir / 'nifty500_web.csv').resolve()}")
    print(f"Saved: {(args.output_dir / 'nifty500_from_nse_tickers.csv').resolve()}")
    print(f"Saved: {(args.output_dir / 'nifty500_missing_from_nse_tickers.csv').resolve()}")


if __name__ == "__main__":
    main()

